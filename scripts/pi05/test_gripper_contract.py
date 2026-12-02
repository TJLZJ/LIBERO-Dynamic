"""Check RTC committed gripper commands with the native incremental gripper.

Run in the simulator .venv (CPU only), with TMPDIR set to the project .tmp.
"""
import unittest
from types import SimpleNamespace
import numpy as np
from robosuite.models.grippers.panda_gripper import PandaGripper
from controlled import ControlledController
from realtime_eval.control import ActionRuntime
from test_controlled import Policy


def mid_gripper():
    # format_action only needs this state; no XML/renderer/GPU is constructed.
    gripper=PandaGripper.__new__(PandaGripper)
    gripper.current_action=np.array([-.25,.25])
    return gripper


class GripperContract(unittest.TestCase):
    def test_prefix_matches_midrange_gripper_at_startup_and_exhaustion(self):
        for execution in (3,10):
            policy=Policy();controller=ControlledController(policy,'task','rtc',execution,10000);controller.reset()
            runtime=ActionRuntime(7,empty_action='zero');actual=mid_gripper();conditioned=mid_gripper()
            for step in range(24):
                count=len(policy.requests)
                controller.tick(SimpleNamespace(obs={},step_idx=step,episode_id='pair'),runtime)
                if len(policy.requests)!=count:
                    conditioned.current_action=actual.current_action.copy()
                request=policy.requests[-1];delay_index=step-request['observation_step']
                action,_,_,underflow,*_=runtime.next_action()
                before=actual.current_action.copy();actual.format_action(action[-1:])
                if underflow:np.testing.assert_array_equal(actual.current_action,before)
                if delay_index<2:
                    prefix=np.asarray(request['action_prefix'])[delay_index]
                    conditioned.format_action(prefix[-1:])
                    np.testing.assert_array_equal(conditioned.current_action,actual.current_action)
                self.assertTrue(np.all(np.abs(actual.current_action)<1),'Test must never rely on saturation')

if __name__=='__main__':unittest.main()
