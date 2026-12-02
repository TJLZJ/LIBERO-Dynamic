"""Fixed-step comparison on native physics; separate from paper realtime scheduler."""
import base64
import io
import json
import urllib.request
import numpy as np
from PIL import Image
from realtime_eval.control import ActionChunkPacket


class HTTPPolicy:
    def __init__(self,url):
        self.url=url.rstrip('/')
        # Policy RPC is an internal endpoint; never send observations to a proxy.
        self.opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.metadata=self.call('/info')
        if self.metadata['action_dim']!=7 or self.metadata['action_horizon']!=10:
            raise ValueError('Expected H10, seven native delta-pose actions')

    def call(self,path,data=None):
        request=urllib.request.Request(self.url+path,data=None if data is None else json.dumps(data,allow_nan=False).encode(),
                                       headers={'Content-Type':'application/json'})
        with self.opener.open(request,timeout=300) as response:return json.load(response)

    def observation(self,obs,language):
        from eval_dynamic_libero_style import _quat2axisangle
        sample={'state':np.concatenate((obs['robot0_eef_pos'],_quat2axisangle(np.asarray(obs['robot0_eef_quat']).copy()),obs['robot0_gripper_qpos'])).tolist(),
                'prompt':language}
        for key,source in [('image','agentview_image'),('wrist_image','robot0_eye_in_hand_image')]:
            # Matches official OpenPI preprocessing. The released dataset videos
            # already contain this rotation, so its decoder must not rotate again.
            rgb=np.ascontiguousarray(np.asarray(obs[source])[::-1,::-1])
            image=Image.fromarray(rgb).resize((224,224),Image.Resampling.BILINEAR)
            buffer=io.BytesIO();image.save(buffer,format='PNG');sample[key]=base64.b64encode(buffer.getvalue()).decode()
        return sample


class ControlledController:
    def __init__(self,policy,language,mode,execution,episode_id,delay=2):
        assert mode in ('sync','async','rtc') and execution in (3,10) and delay==2
        self.policy,self.language,self.mode,self.execution,self.episode_id=policy,language,mode,execution,int(episode_id)
        self.delay=delay;self.horizon=10

    def reset(self):
        self.policy.call('/reset',{'episode_id':self.episode_id})
        self.previous=None;self.previous_original=None;self.previous_observation_step=None;self.schedule=[];self.request=0;self.events=[]

    def tick(self,packet,actions):
        if actions.queue_len:raise RuntimeError('Controlled scheduler owns one action per tick')
        ready=[]
        if not self.schedule:
            old=np.empty((0,7),np.float32) if self.previous is None else self.previous[self.execution:]
            # Underflow executes seven zeros. Panda's gripper command is
            # incremental: zero holds its target; repeating +/-1 would change it.
            prefix=np.zeros((self.horizon,7),np.float32)
            prefix[:len(old)]=old
            request={**self.policy.observation(packet.obs,self.language),'episode_id':self.episode_id,
                'request_id':self.request,'observation_step':packet.step_idx,'inference_mode':self.mode,
                'action_prefix':prefix.tolist(),'delay_steps':self.delay,'prefix_end':max(self.delay,len(old))}
            response=self.policy.call('/predict',request)
            if (response['episode_id'],response['request_id'])!=(self.episode_id,self.request):raise ValueError('Stale response')
            original=np.asarray(response['actions'],np.float32)
            if original.shape!=(10,7) or not np.isfinite(original).all():raise ValueError('Invalid chunk')
            chunk=original.copy();chunk[:,:6]=np.clip(chunk[:,:6],-1,1);chunk[:,6]=np.where(chunk[:,6]>=0,1.,-1.)
            if self.mode=='sync':
                self.schedule=[None]*self.delay+[(chunk[i],original[i],self.request,packet.step_idx) for i in range(self.execution)]
            else:
                self.schedule=[(old[i],self.previous_original[self.execution+i],self.request-1,self.previous_observation_step) if i<len(old) else None for i in range(self.delay)]
                self.schedule += [(chunk[i],original[i],self.request,packet.step_idx) for i in range(self.delay,self.execution)]
            self.previous=chunk;self.previous_original=original;self.previous_observation_step=packet.step_idx
            self.events.append({'request':self.request,'observation_step':packet.step_idx,'mode':self.mode,
                'old_tail_length':len(old),'prefix_end':max(self.delay,len(old)),'server_latency_s':response['latency_s']})
            self.request+=1
        action=self.schedule.pop(0)
        if action is not None:
            command,original,origin,observation_step=action
            ready=[ActionChunkPacket(episode_id=packet.episode_id,chunk_id=origin,
                obs_step_idx=observation_step,submit_step_idx=observation_step,
                available_step_idx=packet.step_idx,policy_elapsed_s=0.,actions=command[None],original_actions=original[None],
                controller='controlled_'+self.mode,metadata={'delay_steps':2,'execution_steps':self.execution,'scheduled_by_request':self.request-1})]
            actions.enqueue(ready[0])
        # Empty ticks use native robot-freezing underflow; world time still advances.
        return ready

    def close(self):pass
    def summary(self):return {'protocol':'fixed_control_steps_v1','mode':self.mode,'H':10,'E':self.execution,'delay_steps':2,
                              'control_freq':20,'requests':self.events,'server_metadata':self.policy.metadata}
