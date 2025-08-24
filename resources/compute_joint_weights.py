import bvh
import quat
import numpy as np
import struct

cylinder_widths = {
    'Hips': 0.0,
    'Spine': 0.15,
    'Spine1': 0.14,
    'Spine2': 0.12,
    'Spine3': 0.125,
    'Neck': 0.10,
    'Neck1': 0.05,
    'Head': 0.06,
    'HeadEnd': 0.08,
    'RightShoulder': 0.08,
    'RightArm': 0.07,
    'RightForeArm': 0.06,
    'RightHand': 0.045,
    'RightHandThumb1': 0.01,
    'RightHandThumb2': 0.01,
    'RightHandThumb3': 0.01,
    'RightHandThumb4': 0.01,
    'RightHandIndex1': 0.01,
    'RightHandIndex2': 0.01,
    'RightHandIndex3': 0.01,
    'RightHandIndex4': 0.01,
    'RightHandMiddle1': 0.01,
    'RightHandMiddle2': 0.01,
    'RightHandMiddle3': 0.01,
    'RightHandMiddle4': 0.01,
    'RightHandRing1': 0.01,
    'RightHandRing2': 0.01,
    'RightHandRing3': 0.01,
    'RightHandRing4': 0.01,
    'RightHandPinky1': 0.01,
    'RightHandPinky2': 0.01,
    'RightHandPinky3': 0.01,
    'RightHandPinky4': 0.01,
    'RightForeArmEnd': 0.01,
    'RightArmEnd': 0.0,
    'LeftShoulder': 0.08,
    'LeftArm': 0.07,
    'LeftForeArm': 0.06,
    'LeftHand': 0.045,
    'LeftHandThumb1': 0.01,
    'LeftHandThumb2': 0.01,
    'LeftHandThumb3': 0.01,
    'LeftHandThumb4': 0.01,
    'LeftHandIndex1': 0.01,
    'LeftHandIndex2': 0.01,
    'LeftHandIndex3': 0.01,
    'LeftHandIndex4': 0.01,
    'LeftHandMiddle1': 0.01,
    'LeftHandMiddle2': 0.01,
    'LeftHandMiddle3': 0.01,
    'LeftHandMiddle4': 0.01,
    'LeftHandRing1': 0.01,
    'LeftHandRing2': 0.01,
    'LeftHandRing3': 0.01,
    'LeftHandRing4': 0.01,
    'LeftHandPinky1': 0.01,
    'LeftHandPinky2': 0.01,
    'LeftHandPinky3': 0.01,
    'LeftHandPinky4': 0.01,
    'LeftForeArmEnd': 0.01,
    'LeftArmEnd': 0.0,
    'RightUpLeg': 0.05,
    'RightLeg': 0.065,
    'RightFoot': 0.065,
    'RightToeBase': 0.045,
    'RightToeBaseEnd': 0.055,
    'RightLegEnd': 0.0,
    'RightUpLegEnd': 0.0,
    'LeftUpLeg': 0.05,
    'LeftLeg': 0.065,
    'LeftFoot': 0.065,
    'LeftToeBase': 0.045,
    'LeftToeBaseEnd': 0.055,
    'LeftLegEnd': 0.0,
    'LeftUpLegEnd': 0.0,
}

bvh_data = bvh.load('geno_bind.bvh')
positions = bvh_data['positions']
rotations = bvh_data['rotations']
parents = bvh_data['parents']
names = bvh_data['names']
offsets = 0.01 * bvh_data['offsets']
order = bvh_data['order']    
positions = 0.01 * positions.astype(np.float32)
rotations = quat.unroll(quat.from_euler(np.radians(rotations), order=bvh_data['order'])).astype(np.float32)
lengths = np.sqrt(np.sum(positions*positions, axis=-1)).mean(axis=0)
lengths[0] = 0.0
nbones = len(names)

print(names)
raise Exception()

print(rotations.shape, positions.shape) 

_, global_positions = quat.fk(rotations[0], positions[0], parents)

######################

def is_descendant(b, c):
    while b != -1:
        if parents[b] == c:
            return True
        else:
            b = parents[b]
    return False

descendants = []
for b in range(nbones):
    dec = []
    for c in range(nbones):
        if is_descendant(c, b):
            dec.append(c)
    descendants.append(dec)

descendants_matrix = np.zeros([nbones, nbones], dtype=np.bool)
for b in range(nbones):
    if len(descendants[b]) > 0:
        descendants_matrix[b,np.asarray(descendants[b])] = True
    
print(descendants_matrix[names.index('RightHand')])

print(descendants_matrix.T[names.index('RightHand')])
    
######################

output = 'float cylinderWidths[] = {\n'
for ni, name in enumerate(names):
    
    output += '%5.3f' % cylinder_widths[name]
    
    if ni != len(names) - 1:
        output += ', '
    
output += '};'

# print(output)

######################

joint_weights_uniform = np.ones([nbones], dtype=np.float32)
print('uniform_weights', joint_weights_uniform)

######################

discount = 0.9

# default 10cm radius assumed
joint_weights_lengths = 0.1 * np.ones([nbones], dtype=np.float32)

for i in range(nbones)[::-1]:
    assert parents[i] < i
    if parents[i] != -1:
        joint_weights_lengths[parents[i]] += (
            discount * (lengths[i] + joint_weights_lengths[i]))

joint_weights_lengths = joint_weights_lengths / joint_weights_lengths.sum()
print('length_weights', joint_weights_lengths)

######################

cylinder_radii = np.array([cylinder_widths[names[b]] for b in range(nbones)])

def cylinder_surface_area_nocap(l, r):
    return l * 2 * np.pi * r

def sample_points_on_cylinder_nocap(hl, r, size=[]):
    angle = 2*np.pi*np.random.uniform(size=size)
    offset = np.random.uniform(size=size) * 2 - 1
    return np.concatenate([
        (r * np.sin(angle))[...,None],
        (r * np.cos(angle))[...,None],
        (hl * offset)[...,None],
    ], axis=-1)

points_per_cylinder = 1000

cylinder_points = []
cylinder_weights = []
cylinder_joints = []
for b in range(1, nbones):
    p = parents[b]
    cs, ce = global_positions[p], global_positions[b]
    
    radius = cylinder_radii[b]
    length = np.sqrt(np.sum((ce - cs)**2, axis=-1)) / 2
    
    direction = (ce - cs) / (length + 1e-8)
    position = (cs + ce) / 2
    rotation = quat.normalize(quat.between(np.array([0,0,1]), direction))
    
    points = sample_points_on_cylinder_nocap(length, radius, size=[points_per_cylinder])
    points = quat.mul_vec(rotation, points) + position
    
    weights = (cylinder_surface_area_nocap(length, radius) * 
        np.ones([points_per_cylinder])) / points_per_cylinder
    
    mask = descendants_matrix[:,b][None].repeat(points_per_cylinder, axis=0)
    
    cylinder_points.append(points)
    cylinder_weights.append(weights)
    cylinder_joints.append(mask)
    
cylinder_points = np.concatenate(cylinder_points, axis=0)
cylinder_weights = np.concatenate(cylinder_weights, axis=0)
cylinder_joints = np.concatenate(cylinder_joints, axis=0)

# import matplotlib.pyplot as plt
# ax = plt.figure().add_subplot(projection='3d')
# ax.set_box_aspect((np.ptp(cylinder_points[:,0]), np.ptp(cylinder_points[:,1]), np.ptp(cylinder_points[:,2])))
# ax.scatter(cylinder_points[:,0], cylinder_points[:,1], cylinder_points[:,2], marker='.')
# plt.show()

vertex_pairwise_distances = np.sqrt(
    np.sum((global_positions[:,None] - cylinder_points[None,:])**2, axis=-1))

joint_weights_cylinder = (cylinder_joints.T * 
    cylinder_weights * vertex_pairwise_distances).sum(axis=1) + 0.001
joint_weights_cylinder = joint_weights_cylinder / joint_weights_cylinder.sum()

print('cylinder_weights', joint_weights_cylinder)

######################

"""
    f.write(struct.pack('I', len(final_posns)))
    f.write(struct.pack('I', len(final_tris)))
    f.write(struct.pack('I', len(joints)))
    f.write(final_posns.tobytes())
    f.write(final_uvs.tobytes())
    f.write(final_norms.tobytes())
    f.write(final_bone_inds.tobytes())
    f.write(final_bone_weis.tobytes())
    f.write(final_tris.tobytes())
    
    
    for i in range(len(bone_parents)):
        f.write(struct.pack('32si', bytes(joints[i], encoding='ascii'), bone_parents[i]))
    
    for i in range(len(bone_parents)):
        f.write(struct.pack('ffffffffff',
            bone_positions[i,0], bone_positions[i,1], bone_positions[i,2],
            bone_rotations[i,0], bone_rotations[i,1], bone_rotations[i,2], bone_rotations[i,3],
            1.0, 1.0, 1.0))
        
"""

with open('Geno.bin', 'rb') as f:
    
    vert_num = struct.unpack('I', f.read(4))[0]
    tri_num = struct.unpack('I', f.read(4))[0]
    joint_num = struct.unpack('I', f.read(4))[0]
    
    assert joint_num == nbones
    
    vert_pos = np.frombuffer(f.read(vert_num * 3 * 4), dtype=np.float32).reshape([vert_num, 3])
    vert_uvs = np.frombuffer(f.read(vert_num * 2 * 4), dtype=np.float32).reshape([vert_num, 2])
    vert_nor = np.frombuffer(f.read(vert_num * 3 * 4), dtype=np.float32).reshape([vert_num, 3])
    vert_bind = np.frombuffer(f.read(vert_num * 4), dtype=np.uint8).reshape([vert_num, 4])
    vert_bwei = np.frombuffer(f.read(vert_num * 4 * 4), dtype=np.float32).reshape([vert_num, 4])
    triangles = np.frombuffer(f.read(tri_num * 3 * 2), dtype=np.uint16).reshape([tri_num, 3])
    
# import matplotlib.pyplot as plt
# ax = plt.figure().add_subplot(projection='3d')
# ax.set_box_aspect((np.ptp(vert_pos[:,0]), np.ptp(vert_pos[:,1]), np.ptp(vert_pos[:,2])))
# ax.scatter(vert_pos[:,0], vert_pos[:,1], vert_pos[:,2], marker='.')
# plt.show()

##########

vert_areas = np.zeros([vert_num])
vert_area_contributors = np.zeros([vert_num])
for v0, v1, v2 in triangles:
    
    area = 0.5 * np.sqrt(np.sum(np.cross(
        vert_pos[v0] - vert_pos[v1],
        vert_pos[v2] - vert_pos[v1])**2, axis=-1))
    
    vert_areas[v0] += area
    vert_areas[v1] += area
    vert_areas[v2] += area
    
    vert_area_contributors[v0] += 1
    vert_area_contributors[v1] += 1
    vert_area_contributors[v2] += 1
    
vert_areas = vert_areas / vert_area_contributors

##########

mesh_joints = np.zeros([vert_num, nbones])
for vi in range(vert_num):
    for bi, bw in zip(vert_bind[vi], vert_bwei[vi]):
        mesh_joints[vi, bi] += bw
        mesh_joints[vi, descendants_matrix[:,bi].astype(np.bool)] += bw

##########

vertex_pairwise_distances = np.sqrt(
    np.sum((global_positions[:,None] - vert_pos[None,:])**2, axis=-1))

joint_weights_mesh = (mesh_joints.T * 
    vert_areas * vertex_pairwise_distances).sum(axis=1) + 0.001
joint_weights_mesh = joint_weights_mesh / joint_weights_mesh.sum()

print('mesh_weights', joint_weights_mesh)

######################

np.savez('joint_weights.npz',
    joint_weights_uniform=joint_weights_uniform,
    joint_weights_fk=joint_weights_uniform,
    joint_weights_lengths=joint_weights_lengths,
    joint_weights_cylinder=joint_weights_cylinder,
    joint_weights_mesh=joint_weights_mesh)
    
    
######################

def pretty_print(name, weights):
    
    output = ""
    output += "%s = {\n" % name
    for wi, w in enumerate(weights):
        if wi == len(weights) - 1:
            output += ('    \"%s\":%s %10.8f\n' % (names[wi], " "*(16 - len(names[wi])), w))            
        else:
            output += ('    \"%s\":%s %10.8f,\n' % (names[wi], " "*(16 - len(names[wi])), w))
    
    output += "}\n"
    print(output)
    
    
pretty_print('weights_lengths', joint_weights_lengths)
pretty_print('weights_cylinders', joint_weights_cylinder)
pretty_print('weights_mesh', joint_weights_mesh)
