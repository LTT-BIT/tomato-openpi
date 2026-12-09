import numpy as np
from openpi.training.local_recap import PreserveLocalSupervision
from openpi.training.recap import global_feedback
from openpi.training.local_recap import LocalRecapBatch
import jax


def test_global_supervision_and_existing_58d_horizon_are_preserved():
    label,known,conflict=global_feedback([[0,0,None,None]],np.array([[1,1,0,0]],bool))
    data={'action':np.ones((50,58),np.float32),'recap.local01_condition':np.array([0,0,-1,-1]),
          'recap.local01_known':np.array([1,1,0,0],bool),'recap.max_horizon':np.array([3,2,0,0]),
          'recap.action_mask':np.array([True]*29+[False]*29),'quality_label':label[0],
          'quality_known':known[0],'quality_conflict':conflict[0],
          'source_timestamp_ns':123,'episode_index':0,'source_frame_index':8}
    result=PreserveLocalSupervision(lambda x:dict(actions=x['action'].copy()))(data)
    assert result['bc_action_weight'].shape==(50,58)
    assert result['bc_action_weight'].sum()==3*7+2*22
    supervision=result['recap_supervision']
    assert supervision['quality_label'].shape==() and supervision['quality_known']
    assert not any(k in supervision for k in ('ownership','local01_condition','intervention_id_by_part'))
    assert np.all(result['actions'][result['bc_action_weight']==0]==0)
    batch=LocalRecapBatch({'state':np.zeros((1,58))},result['actions'],np.ones(1),result['bc_action_weight'],supervision)
    cloned=jax.tree.map(lambda x:x,batch)
    assert len(cloned)==4 and cloned.recap_supervision['quality_label'].shape==()
