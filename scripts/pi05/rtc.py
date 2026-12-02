"""Inference-time RTC guidance ported to OpenPI's reversed flow-time convention.

Algorithm: Physical-Intelligence/real-time-chunking-kinetix src/model.py.
Upstream uses noise at t=0. OpenPI uses noise at t=1, hence x0=x-t*v
and a MINUS guidance correction to the velocity integrated with negative dt.
See THIRD_PARTY_RTC_LICENSE.txt for the upstream MIT license.
"""
import einops
import flax.nnx as nnx
import jax
import jax.numpy as jnp
from openpi.models import model as model_api
from openpi.models.pi0 import make_attn_mask


def prefix_weights(delay, end, horizon):
    start = jnp.minimum(delay, end)
    w = jnp.clip((start-1-jnp.arange(horizon))/(end-start+1)+1,0,1)
    w = w*jnp.expm1(w)/(jnp.e-1)
    return jnp.where(jnp.arange(horizon) >= end,0,w)


def guided_velocity(velocity, x, time, prefix, weights, max_weight=5.):
    def denoiser(z):
        v = velocity(z)
        return z-time*v, v
    clean, pullback, v = jax.vjp(denoiser,x,has_aux=True)
    error = (prefix-clean)*weights
    correction = pullback(error)[0]
    forward_time = 1-time
    inv_r2 = (forward_time**2+time**2)/jnp.maximum(time**2,1e-12)
    weight = jnp.minimum(time/jnp.maximum(forward_time,1e-12)*inv_r2,max_weight)
    return v-weight*correction


class RTCPolicy(nnx.Module):
    def __init__(self, policy):
        self.policy = policy

    def sample(self,rng,observation,prefix,delay,prefix_end,action_mask,*,num_steps=10,noise=None):
        model = self.policy
        observation = model_api.preprocess_observation(None,observation,train=False)
        batch = observation.state.shape[0]
        if noise is None:
            noise = jax.random.normal(rng,(batch,model.action_horizon,model.action_dim))
        tokens, mask, ar_mask = model.embed_prefix(observation)
        _, cache = model.PaliGemma.llm([tokens,None],mask=make_attn_mask(mask,ar_mask),
                                      positions=jnp.cumsum(mask,axis=1)-1)
        # Only physical action dimensions carry prefix constraints; padding is ignored.
        weights = prefix_weights(delay,prefix_end,model.action_horizon)[None,:,None]
        weights = weights*action_mask[None,None,:]
        def step(i,x):
            t = 1.-i/num_steps
            def velocity(z):
                suffix, smask, sar, cond = model.embed_suffix(observation,z,jnp.broadcast_to(t,batch))
                full_mask = jnp.concatenate([einops.repeat(mask,"b p -> b s p",s=suffix.shape[1]),
                                             make_attn_mask(smask,sar)],axis=-1)
                positions = jnp.sum(mask,axis=-1)[:,None]+jnp.cumsum(smask,axis=-1)-1
                (_,out),_ = model.PaliGemma.llm([None,suffix],mask=full_mask,positions=positions,
                                               kv_cache=cache,adarms_cond=[None,cond])
                return model.action_out_proj(out[:,-model.action_horizon:])
            v = guided_velocity(velocity,x,t,prefix,weights)
            return x-v/num_steps
        return jax.lax.fori_loop(0,num_steps,step,noise)
