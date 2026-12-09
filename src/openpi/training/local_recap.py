"""Field adaptation only: standard LeRobotDataset -> existing OpenPI transforms."""
import dataclasses
import jax
import numpy as np
from openpi import transforms
from openpi.training import config
from openpi.policies.fr3_sharpa_policy import Fr3SharpaInputs,Fr3SharpaOutputs,_parse_image

PARTS=(7,22,7,22)


@jax.tree_util.register_pytree_node_class
class LocalRecapBatch(tuple):
    """The existing four training items, with separate scalar supervision."""
    def __new__(cls,observation,actions,loss_weight,action_weight,supervision):
        out=super().__new__(cls,(observation,actions,loss_weight,action_weight))
        out.recap_supervision=supervision
        return out

    def tree_flatten(self):
        return (*tuple(self),self.recap_supervision),None

    @classmethod
    def tree_unflatten(cls,aux,children):
        return cls(*children)


@dataclasses.dataclass(frozen=True)
class PreserveLocalSupervision:
    transform: object

    def __call__(self,data):
        condition=np.asarray(data['recap.local01_condition'],np.int8)
        known=np.asarray(data['recap.local01_known'],bool)
        horizon=np.asarray(data['recap.max_horizon'],np.int64)
        mask=np.asarray(data['recap.action_mask'],bool)
        actions=np.asarray(data['action']);h=actions.shape[0]
        if condition.shape!=(4,) or known.shape!=(4,) or horizon.shape!=(4,) or mask.shape!=(58,):
            raise ValueError('Invalid Local RECAP supervision shapes')
        if (np.any(condition[~known]!=-1) or not np.isin(condition[known],[0,1]).all()
                or np.any(horizon[~known]) or np.any(horizon<0)):
            raise ValueError('Unknown must remain unsupervised, not negative')
        weight=(np.arange(h)[:,None]<np.repeat(horizon,PARTS)[None,:]) & mask[None,:] & np.repeat(known,PARTS)[None,:]
        if 'action_is_pad' in data:weight &= ~np.asarray(data['action_is_pad'],bool)[:,None]
        result=self.transform(data)
        result['bc_action_weight']=weight.astype(np.float32)
        result['actions']=np.where(weight,result['actions'],0).astype(np.float32)
        result['recap_supervision']=dict(
            quality_label=np.asarray(data['quality_label'],np.float32),quality_known=np.asarray(data['quality_known'],bool),
            quality_conflict=np.asarray(data['quality_conflict'],bool),
            action_mask=mask,max_horizon=horizon.astype(np.int32),
            episode_index=np.asarray(data['episode_index'],np.int32),source_frame_index=np.asarray(data['source_frame_index'],np.int32))
        return result


@dataclasses.dataclass(frozen=True)
class LocalInputs:
    model_type: object

    def __call__(self,data):
        out=Fr3SharpaInputs(self.model_type)(data)
        keys=('base_0_rgb','left_wrist_0_rgb','right_wrist_0_rgb','interaction_0_rgb')
        available=np.asarray(data['observation/images_available'],bool)
        out['image'][keys[3]]=_parse_image(data['observation/interaction_image'])
        out['image_mask']={k:available[i] for i,k in enumerate(keys)}
        return out


@dataclasses.dataclass(frozen=True)
class LocalRecapDataConfig(config.LeRobotFr3SharpaDataConfig):
    """Use the ordinary LeRobot/OpenPI loader, not V1Reader/RecapPolicyDataset."""

    def create(self,assets_dirs,model_config):
        return dataclasses.replace(super().create(assets_dirs,model_config),recap_local=True,prompt_from_task=True)

    def create_vector_transforms(self,model_config):
        if model_config.action_dim!=58:raise ValueError('Local RECAP requires canonical58')
        repack=transforms.Group(inputs=[transforms.RepackTransform({
            'observation/state':'observation.state','observation/image':'observation.images.head',
            'observation/left_wrist_image':'observation.images.wrist_left',
            'observation/right_wrist_image':'observation.images.wrist_right',
            'observation/interaction_image':'observation.images.interaction',
            'observation/images_available':'observation.image_available','actions':'action','prompt':'prompt'})])
        vectors=transforms.Group(inputs=[LocalInputs(model_config.model_type)],outputs=[Fr3SharpaOutputs()])
        if self.extra_delta_transform:
            mask=transforms.make_bool_mask(7,-22,7,-22)
            vectors=vectors.push(inputs=[transforms.DeltaActions(mask)],outputs=[transforms.AbsoluteActions(mask)])
        return repack,vectors
