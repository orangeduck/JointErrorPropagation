import os
import sys
import numpy as np
import bvh
import quat

# Joint Order

joint_order = [
    'Hips',
    'Spine',
    'Spine1',
    'Spine2',
    'Spine3',
    'Neck',
    'Neck1',
    'Head',
    'HeadEnd',
    'RightShoulder',
    'RightArm',
    'RightForeArm',
    'RightHand',
    'RightHandThumb1',
    'RightHandThumb2',
    'RightHandThumb3',
    'RightHandThumb4',
    'RightHandIndex1',
    'RightHandIndex2',
    'RightHandIndex3',
    'RightHandIndex4',
    'RightHandMiddle1',
    'RightHandMiddle2',
    'RightHandMiddle3',
    'RightHandMiddle4',
    'RightHandRing1',
    'RightHandRing2',
    'RightHandRing3',
    'RightHandRing4',
    'RightHandPinky1',
    'RightHandPinky2',
    'RightHandPinky3',
    'RightHandPinky4',
    'RightForeArmEnd',
    'RightArmEnd',
    'LeftShoulder',
    'LeftArm',
    'LeftForeArm',
    'LeftHand',
    'LeftHandThumb1',
    'LeftHandThumb2',
    'LeftHandThumb3',
    'LeftHandThumb4',
    'LeftHandIndex1',
    'LeftHandIndex2',
    'LeftHandIndex3',
    'LeftHandIndex4',
    'LeftHandMiddle1',
    'LeftHandMiddle2',
    'LeftHandMiddle3',
    'LeftHandMiddle4',
    'LeftHandRing1',
    'LeftHandRing2',
    'LeftHandRing3',
    'LeftHandRing4',
    'LeftHandPinky1',
    'LeftHandPinky2',
    'LeftHandPinky3',
    'LeftHandPinky4',
    'LeftForeArmEnd',
    'LeftArmEnd',
    'RightUpLeg',
    'RightLeg',
    'RightFoot',
    'RightToeBase',
    'RightToeBaseEnd',
    'RightLegEnd',
    'RightUpLegEnd',
    'LeftUpLeg',
    'LeftLeg',
    'LeftFoot',
    'LeftToeBase',
    'LeftToeBaseEnd',
    'LeftLegEnd',
    'LeftUpLegEnd',
]

# Load all training data

training_files = [f for f in os.listdir('train') if f.lower().endswith('.bvh')]

range_starts = []
range_lengths = []
Xpos = []
Xrot = []
parents = None
names = None
offsets = None
order = None
nframes = 0

for fi, file in enumerate(training_files):
    
    print('Loading %i of %i - %s...' % (fi, len(training_files), file))
    
    bvh_data = bvh.load(os.path.join('train', file))
    
    bvh_order = np.array([bvh_data['names'].index(n) for n in joint_order])
    
    print(bvh_order)
    
    positions = bvh_data['positions'][:,bvh_order]
    rotations = bvh_data['rotations'][:,bvh_order]
    if parents is None:
        parents = bvh_data['parents']
        names = [bvh_data['names'][i] for i in bvh_order]
        offsets = 0.01 * bvh_data['offsets'][bvh_order]
        order = bvh_data['order']
    else:
        assert np.all(parents == bvh_data['parents'])
        assert names == bvh_data['names']
        assert order == bvh_data['order']
        # assert np.all(offsets == bvh_data['offsets'])
        
    positions = 0.01 * positions.astype(np.float32)
    rotations = quat.unroll(quat.from_euler(np.radians(rotations), order=bvh_data['order'])).astype(np.float32)
    
    frame_num = len(positions)
    
    Xpos.append(positions)
    Xrot.append(rotations)
    
    range_starts.append(nframes)
    range_lengths.append(frame_num)
    
    nframes += frame_num
    
    # if fi == 20: break
    

range_starts = np.array(range_starts, dtype=np.int32)
range_lengths = np.array(range_lengths, dtype=np.int32)
Xpos = np.concatenate(Xpos, axis=0)
Xrot = np.concatenate(Xrot, axis=0)

# Compute Velocities

print('Computing Velocities...')

Xvel = np.zeros_like(Xpos)
Xang = np.zeros_like(Xpos)

for rs, rl in zip(range_starts, range_lengths):
    
    re = rs + rl
    
    Xvel[rs+1:re-1] = (
        0.5 * (Xpos[rs+2:re  ] - Xpos[rs+1:re-1]) * 60.0 +
        0.5 * (Xpos[rs+1:re-1] - Xpos[rs  :re-2]) * 60.0)
    Xvel[rs+0] = Xvel[rs+1] - (Xvel[rs+3] - Xvel[rs+2])
    Xvel[re-1] = Xvel[re-2] + (Xvel[re-2] - Xvel[re-3])

    Xang[rs+1:re-1] = (
        0.5 * quat.to_scaled_angle_axis(quat.abs(quat.mul_inv(Xrot[rs+2:re  ], Xrot[rs+1:re-1]))) * 60.0 +
        0.5 * quat.to_scaled_angle_axis(quat.abs(quat.mul_inv(Xrot[rs+1:re-1], Xrot[rs  :re-2]))) * 60.0)
    Xang[rs+0] = Xang[rs+1] - (Xang[rs+3] - Xang[rs+2])
    Xang[re-1] = Xang[re-2] + (Xang[re-2] - Xang[re-3])

np.savez('database.npz',
    range_starts=range_starts,
    range_lengths=range_lengths,
    Xpos=Xpos,
    Xrot=Xrot,
    Xvel=Xvel,
    Xang=Xang,
    offsets=offsets,
    names=names,
    parents=parents)
