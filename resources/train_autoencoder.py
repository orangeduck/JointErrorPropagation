import sys
import struct

import numpy as np
import tquat
import txform
import quat
import xform
import bvh

import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

# Networks

class MLP(nn.Module):

    def __init__(self, input_size, output_size, hidden_size=512):
        super(MLP, self).__init__()
        
        self.linear0 = nn.Linear(input_size, hidden_size)
        self.linear1 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        return self.linear1(F.elu(self.linear0(x)))
        
    def save(self, filename, mean_in, std_in, mean_out, std_out):
        
        with torch.no_grad():
            
            with open(filename, 'wb') as f:
                f.write(struct.pack('I', mean_in.shape[0]) + mean_in.cpu().numpy().astype(np.float32).ravel().tobytes())
                f.write(struct.pack('I', std_in.shape[0]) + std_in.cpu().numpy().astype(np.float32).ravel().tobytes())
                f.write(struct.pack('I', mean_out.shape[0]) + mean_out.cpu().numpy().astype(np.float32).ravel().tobytes())
                f.write(struct.pack('I', std_out.shape[0]) + std_out.cpu().numpy().astype(np.float32).ravel().tobytes())
                f.write(struct.pack('I', 2))
                f.write(struct.pack('II', *self.linear0.weight.T.shape) + self.linear0.weight.T.cpu().numpy().astype(np.float32).ravel().tobytes())
                f.write(struct.pack('I', *self.linear0.bias.shape) + self.linear0.bias.cpu().numpy().astype(np.float32).ravel().tobytes())
                f.write(struct.pack('II', *self.linear1.weight.T.shape) + self.linear1.weight.T.cpu().numpy().astype(np.float32).ravel().tobytes())
                f.write(struct.pack('I', *self.linear1.bias.shape) + self.linear1.bias.cpu().numpy().astype(np.float32).ravel().tobytes())

        
# Training procedure

if __name__ == '__main__':
    
    # Load data
    
    print('Loading Data...')
    
    database = np.load('database.npz')

    range_starts = database['range_starts']
    range_lengths = database['range_lengths']
    range_stops = range_starts + range_lengths
    
    Xpos = database['Xpos']
    Xrot = database['Xrot']
    Xvel = database['Xvel']
    Xang = database['Xang']
    
    offsets = database['offsets']
    names = database['names']
    parents = database['parents']
    
    nframes = len(Xpos)
    nbones = len(parents)
    nlatent = 256
    
    # Parameters
    
    seed = 1234
    batchsize = 512
    lr = 0.001
    niter = 100000
    dt = 1.0 / 60.0
    # device = 'cuda'
    device = 'cpu'
    
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    
    # Compute Local Root and Joint Lengths
    
    Xxfm = quat.to_xform(Xrot)
    Xtxy = quat.to_xform_xy(Xrot).astype(np.float32)    
    Xrvel = quat.inv_mul_vec(Xrot[:,0], Xvel[:,0])
    Xrang = quat.inv_mul_vec(Xrot[:,0], Xang[:,0])
    
    # Joint Weight Mode
    
    mode = 'uniform'
    # mode = 'fk'
    # mode = 'lengths'
    # mode = 'cylinder'
    # mode = 'mesh'
    
    joint_weights = torch.as_tensor(np.load('joint_weights.npz')['joint_weights_'+mode], dtype=torch.float32, device=device)
    
    # Compute means/stds
    
    decoder_mean_out = torch.as_tensor(np.hstack([
        Xpos[:,1:].mean(axis=0).ravel(),
        Xtxy[:,1:].mean(axis=0).ravel(),
        Xvel[:,1:].mean(axis=0).ravel(),
        Xang[:,1:].mean(axis=0).ravel(),
        Xrvel.mean(axis=0).ravel(),
        Xrang.mean(axis=0).ravel(),
    ]).astype(np.float32), device=device)
    
    decoder_std_out = torch.as_tensor(np.hstack([
        Xpos[:,1:].std(axis=0).ravel(),
        Xtxy[:,1:].std(axis=0).ravel(),
        Xvel[:,1:].std(axis=0).ravel(),
        Xang[:,1:].std(axis=0).ravel(),
        Xrvel.std(axis=0).ravel(),
        Xrang.std(axis=0).ravel(),
    ]).astype(np.float32), device=device)
    
    encoder_mean_in = torch.as_tensor(np.hstack([
        Xpos[:,1:].mean(axis=0).ravel(),
        Xtxy[:,1:].mean(axis=0).ravel(),
        Xvel[:,1:].mean(axis=0).ravel(),
        Xang[:,1:].mean(axis=0).ravel(),
        Xrvel.mean(axis=0).ravel(),
        Xrang.mean(axis=0).ravel(),
    ]).astype(np.float32), device=device)
    
    encoder_std_in = torch.as_tensor(np.hstack([
        np.std(Xpos[:,1:], axis=0).mean().repeat((nbones-1)*3),
        np.std(Xtxy[:,1:], axis=0).mean().repeat((nbones-1)*6),
        np.std(Xvel[:,1:], axis=0).mean().repeat((nbones-1)*3),
        np.std(Xang[:,1:], axis=0).mean().repeat((nbones-1)*3),
        np.std(Xrvel, axis=0).mean().repeat(3),
        np.std(Xrang, axis=0).mean().repeat(3),
    ]).astype(np.float32), device=device) + 0.01

    # Compute FK

    if mode == 'fk':
        
        print('Computing FK...')

        Xglo_xfm, Xglo_pos, Xglo_vel, Xglo_ang = xform.fk_vel(
            Xxfm, Xpos, Xvel, Xang, parents)
        
    
    # Make PyTorch tensors
    
    Xpos = torch.as_tensor(Xpos, device=device)
    Xrot = torch.as_tensor(Xrot, device=device)
    Xtxy = torch.as_tensor(Xtxy, device=device)
    Xvel = torch.as_tensor(Xvel, device=device)
    Xang = torch.as_tensor(Xang, device=device)
    Xrvel = torch.as_tensor(Xrvel, device=device)
    Xrang = torch.as_tensor(Xrang, device=device)
    
    if mode == 'fk':
       
       Xglo_xfm = torch.as_tensor(Xglo_xfm, device=device)
       Xglo_pos = torch.as_tensor(Xglo_pos, device=device)
       Xglo_vel = torch.as_tensor(Xglo_vel, device=device)
       Xglo_ang = torch.as_tensor(Xglo_ang, device=device)

    # Make networks
    
    network_encoder = MLP(len(encoder_mean_in), nlatent).to(device)
    network_decoder = MLP(nlatent, len(decoder_mean_out)).to(device)

    # Function to generate test animation for comparison
    
    def generate_animation():
        
        #######################################
        
        def ground_subject_test():
            bvh_data = bvh.load('test/ground1_subject1.bvh')
            
            positions = bvh_data['positions'].copy()
            rotations = quat.unroll(quat.from_euler(np.radians(bvh_data['rotations']), order=bvh_data['order']))
            
            # Convert from cm to m
            positions = (0.01 * positions).astype(np.float32)

            Xvel = np.zeros_like(positions)
            Xang = np.zeros_like(positions)
            
            Xvel[:-1] = (positions[1:] - positions[:-1]) * 60.0
            Xvel[-1] = Xvel[-2]
            
            Xang[:-1] = quat.to_scaled_angle_axis(quat.abs(quat.mul_inv(rotations[1:], rotations[:-1]))) * 60.0
            Xang[-1] = Xang[-2]
            
            Xrvel = quat.inv_mul_vec(rotations[:,0], Xvel[:,0])
            Xrang = quat.inv_mul_vec(rotations[:,0], Xang[:,0])
            
            pose_vector = np.concatenate([
                positions[:,1:].reshape([len(positions), -1]),
                quat.to_xform_xy(rotations[:,1:]).reshape([len(positions), -1]),
                Xvel[:,1:].reshape([len(positions), -1]),
                Xang[:,1:].reshape([len(positions), -1]),
                Xrvel[:].reshape([len(positions), -1]),
                Xrang[:].reshape([len(positions), -1]),
            ], axis=-1).astype(np.float32)
            
            with torch.no_grad():
                Z = network_encoder((torch.as_tensor(pose_vector) - encoder_mean_in) / encoder_std_in)
                Xtil = (network_decoder(Z) * decoder_std_out + decoder_mean_out).cpu().numpy()

            # Extract required components
            
            nbones = positions.shape[1]
            
            Xtil_pos = Xtil[:, 0*(nbones-1): 3*(nbones-1)].reshape([len(positions), nbones-1, 3])
            Xtil_txy = Xtil[:, 3*(nbones-1): 9*(nbones-1)].reshape([len(positions), nbones-1, 3, 2])
            Xtil_rvel = Xtil[:,15*(nbones-1)+0:15*(nbones-1)+3].reshape([len(positions), 3])
            Xtil_rang = Xtil[:,15*(nbones-1)+3:15*(nbones-1)+6].reshape([len(positions), 3])
            
            Xtil_rot = quat.from_xform_xy(Xtil_txy)
            Xtil_pos = Xtil_pos
            Xtil_rvel = Xtil_rvel
            Xtil_rang = Xtil_rang
                    
            Xtil_rot = np.concatenate([rotations[:,0:1], Xtil_rot], axis=1)
            Xtil_pos = np.concatenate([positions[:,0:1], Xtil_pos], axis=1)

            # Write BVH
            
            try:
                bvh.save('test_Xgnd.bvh', {
                    'rotations': np.degrees(quat.to_euler(rotations[:])),
                    'positions': positions[:],
                    'offsets': positions[0],
                    'parents': bvh_data['parents'],
                    'names': bvh_data['names'],
                    'order': 'zyx'
                })
                
                bvh.save('test_Xtil.bvh', {
                    'rotations': np.degrees(quat.to_euler(Xtil_rot)),
                    'positions': Xtil_pos,
                    'offsets': Xtil_pos[0],
                    'parents': bvh_data['parents'],
                    'names': bvh_data['names'],
                    'order': 'zyx'
                })
            except IOError as e:
                print(e)
        
        ground_subject_test()
        
        #######################################        
        
        with torch.no_grad():
            
            # Get slice of database for first clip
            
            start = range_starts[2]
            stop = min(start + 1000, range_stops[2])
            
            Xgnd_pos = Xpos[start:stop]
            Xgnd_rot = Xrot[start:stop]
            Xgnd_txy = Xtxy[start:stop]
            Xgnd_vel = Xvel[start:stop]
            Xgnd_ang = Xang[start:stop]
            Xgnd_rvel = Xrvel[start:stop]
            Xgnd_rang = Xrang[start:stop]
            
            # Pass through AutoEncoder
            
            Xtil = network_decoder(network_encoder((torch.cat([
                Xgnd_pos[:,1:].reshape([stop-start, -1]),
                Xgnd_txy[:,1:].reshape([stop-start, -1]),
                Xgnd_vel[:,1:].reshape([stop-start, -1]),
                Xgnd_ang[:,1:].reshape([stop-start, -1]),
                Xgnd_rvel.reshape([stop-start, -1]),
                Xgnd_rang.reshape([stop-start, -1]),
            ], dim=-1) - encoder_mean_in) / encoder_std_in)) * decoder_std_out + decoder_mean_out
            
            # Extract required components
            
            Xtil_pos = Xtil[:, 0*(nbones-1): 3*(nbones-1)].reshape([stop-start, nbones-1, 3])
            Xtil_txy = Xtil[:, 3*(nbones-1): 9*(nbones-1)].reshape([stop-start, nbones-1, 3, 2])
            Xtil_rvel = Xtil[:,15*(nbones-1)+0:15*(nbones-1)+3].reshape([stop-start, 3])
            Xtil_rang = Xtil[:,15*(nbones-1)+3:15*(nbones-1)+6].reshape([stop-start, 3])
            
            # Convert to quat and convert to numpy
            
            Xtil_rot = quat.from_xform_xy(Xtil_txy.cpu().numpy())
            Xtil_pos = Xtil_pos.cpu().numpy()
            Xtil_rvel = Xtil_rvel.cpu().numpy()
            Xtil_rang = Xtil_rang.cpu().numpy()
            
            """
            # Integrate root displacement
            
            Xtil_rootrot = [Xgnd_rot[0,0].cpu().numpy()]
            Xtil_rootpos = [Xgnd_pos[0,0].cpu().numpy()]
            for i in range(1, Xgnd_pos.shape[0]):
                Xtil_rootpos.append(Xtil_rootpos[-1] + quat.mul_vec(Xtil_rootrot[-1], Xtil_rvel[i-1]) * dt)
                Xtil_rootrot.append(quat.mul(Xtil_rootrot[-1], quat.from_scaled_angle_axis(quat.mul_vec(Xtil_rootrot[-1], Xtil_rang[i-1]) * dt)))
            
            Xtil_rootrot = np.concatenate([r[np.newaxis] for r in Xtil_rootrot])
            Xtil_rootpos = np.concatenate([p[np.newaxis] for p in Xtil_rootpos])
            
            Xtil_rot = np.concatenate([Xtil_rootrot[:,np.newaxis], Xtil_rot], axis=1)
            Xtil_pos = np.concatenate([Xtil_rootpos[:,np.newaxis], Xtil_pos], axis=1)
            """
            
            # Copy Root from ground truth
            
            Xtil_rot = np.concatenate([Xgnd_rot[:,0:1].cpu().numpy(), Xtil_rot], axis=1)
            Xtil_pos = np.concatenate([Xgnd_pos[:,0:1].cpu().numpy(), Xtil_pos], axis=1)
            
            # Write BVH
            
            try:
                bvh.save('Xgnd.bvh', {
                    'rotations': np.degrees(quat.to_euler(Xgnd_rot.cpu().numpy())),
                    'positions': Xgnd_pos.cpu().numpy(),
                    'offsets': Xgnd_pos[0].cpu().numpy(),
                    'parents': parents,
                    'names': names,
                    'order': 'zyx'
                })
                
                bvh.save('Xtil.bvh', {
                    'rotations': np.degrees(quat.to_euler(Xtil_rot)),
                    'positions': Xtil_pos,
                    'offsets': Xtil_pos[0],
                    'parents': parents,
                    'names': names,
                    'order': 'zyx'
                })
            except IOError as e:
                print(e)
                
    # Train
    
    print('Training...')
    
    writer = SummaryWriter()

    optimizer = torch.optim.AdamW(
        list(network_encoder.parameters()) + 
        list(network_decoder.parameters()), 
        lr=lr,
        amsgrad=True,
        weight_decay=0.001)
        
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: 1.0 - float(i) / (niter - 1))
    
    rolling_loss = None
    
    sys.stdout.write('\n')
    
    for i in range(niter):
    
        optimizer.zero_grad()
        
        # Extract batch
        
        batch = torch.randint(0, nframes, size=[batchsize], device=device)
        
        Xgnd_pos = Xpos[batch]
        Xgnd_txy = Xtxy[batch]
        Xgnd_vel = Xvel[batch]
        Xgnd_ang = Xang[batch]
        Xgnd_rvel = Xrvel[batch]
        Xgnd_rang = Xrang[batch]
        
        if mode == 'fk':
            Xgnd_glo_pos = Xglo_pos[batch]
            Xgnd_glo_xfm = Xglo_xfm[batch]
            Xgnd_glo_vel = Xglo_vel[batch]
            Xgnd_glo_ang = Xglo_ang[batch]
        
        # AutoEncode
        
        Z = network_encoder((torch.cat([
                Xgnd_pos[:,1:].reshape([batchsize, -1]),
                Xgnd_txy[:,1:].reshape([batchsize, -1]),
                Xgnd_vel[:,1:].reshape([batchsize, -1]),
                Xgnd_ang[:,1:].reshape([batchsize, -1]),
                Xgnd_rvel.reshape([batchsize, -1]),
                Xgnd_rang.reshape([batchsize, -1]),
            ], dim=-1) - encoder_mean_in) / encoder_std_in)
        
        Xtil = network_decoder(Z) * decoder_std_out + decoder_mean_out
        
        Xtil_pos = Xtil[:, 0*(nbones-1): 3*(nbones-1)].reshape([batchsize, nbones-1, 3])
        Xtil_txy = Xtil[:, 3*(nbones-1): 9*(nbones-1)].reshape([batchsize, nbones-1, 3, 2])
        Xtil_vel = Xtil[:, 9*(nbones-1):12*(nbones-1)].reshape([batchsize, nbones-1, 3])
        Xtil_ang = Xtil[:,12*(nbones-1):15*(nbones-1)].reshape([batchsize, nbones-1, 3])
        Xtil_rvel = Xtil[:,15*(nbones-1)+0:15*(nbones-1)+3].reshape([batchsize, 3])
        Xtil_rang = Xtil[:,15*(nbones-1)+3:15*(nbones-1)+6].reshape([batchsize, 3])
        
        # Add root bone from ground truth
        
        Xtil_pos = torch.cat([Xgnd_pos[:,0:1], Xtil_pos], dim=1)
        Xtil_txy = torch.cat([Xgnd_txy[:,0:1], Xtil_txy], dim=1)
        Xtil_vel = torch.cat([Xgnd_vel[:,0:1], Xtil_vel], dim=1)
        Xtil_ang = torch.cat([Xgnd_ang[:,0:1], Xtil_ang], dim=1)
        
        if mode == 'fk':
            
            # Perform FK
            
            Xtil_xfm = txform.from_xy(Xtil_txy)

            Xtil_glo_xfm, Xtil_glo_pos, Xtil_glo_vel, Xtil_glo_ang = txform.fk_vel(
                Xtil_xfm, Xtil_pos, Xtil_vel, Xtil_ang, parents)
            
            # Compute losses
            
            loss_loc_pos = torch.mean(75.0 * 0.1 * torch.abs(Xgnd_pos - Xtil_pos))
            loss_loc_txy = torch.mean(10.0 * 0.1 * torch.abs(Xgnd_txy - Xtil_txy))
            loss_loc_vel = torch.mean(100.0 * 0.1 * torch.abs(Xgnd_vel - Xtil_vel))
            loss_loc_ang = torch.mean(3.0 * 0.1 * torch.abs(Xgnd_ang - Xtil_ang))
            loss_loc_rvel = torch.mean(0.25 * torch.abs(Xgnd_rvel - Xtil_rvel))
            loss_loc_rang = torch.mean(0.2 * torch.abs(Xgnd_rang - Xtil_rang))

            loss_glo_pos = torch.mean(10.0 * torch.abs(Xgnd_glo_pos - Xtil_glo_pos))
            loss_glo_xfm = torch.mean(4.0 * torch.abs(Xgnd_glo_xfm - Xtil_glo_xfm))
            loss_glo_vel = torch.mean(2.5 * torch.abs(Xgnd_glo_vel - Xtil_glo_vel))
            loss_glo_ang = torch.mean(1.0 * torch.abs(Xgnd_glo_ang - Xtil_glo_ang))
            
            loss_reg = torch.mean(0.001 * torch.abs(Z))
            
            loss = (
                loss_loc_pos + 
                loss_loc_txy + 
                loss_loc_vel + 
                loss_loc_ang + 
                loss_loc_rvel + 
                loss_loc_rang + 
                loss_glo_pos + 
                loss_glo_xfm + 
                loss_glo_vel + 
                loss_glo_ang +
                loss_reg)
        
            # Backprop
            
            loss.backward()

            optimizer.step()
        
            # Logging
            
            writer.add_scalar('autoencoder/loss', loss.item(), i)
            
            writer.add_scalars('autoencoder/loss_terms', {
                'loc_pos': loss_loc_pos.item(),
                'loc_txy': loss_loc_txy.item(),
                'loc_vel': loss_loc_vel.item(),
                'loc_ang': loss_loc_ang.item(),
                'loc_rvel': loss_loc_rvel.item(),
                'loc_rang': loss_loc_rang.item(),
                'glo_pos': loss_glo_pos.item(),
                'glo_xfm': loss_glo_xfm.item(),
                'glo_vel': loss_glo_vel.item(),
                'glo_ang': loss_glo_ang.item(),
                'reg': loss_reg.item(),
            }, i)
            
        else:
        
            # Compute losses
            
            loss_loc_pos = torch.mean(75.0 * joint_weights[:,None] * torch.abs(Xgnd_pos - Xtil_pos))
            loss_loc_txy = torch.mean(10.0 * joint_weights[:,None,None] * torch.abs(Xgnd_txy - Xtil_txy))
            loss_loc_vel = torch.mean(100.0 * joint_weights[:,None] * torch.abs(Xgnd_vel - Xtil_vel))
            loss_loc_ang = torch.mean(3.0 * joint_weights[:,None] * torch.abs(Xgnd_ang - Xtil_ang))
            loss_loc_rvel = torch.mean(0.25 * torch.abs(Xgnd_rvel - Xtil_rvel))
            loss_loc_rang = torch.mean(0.2 * torch.abs(Xgnd_rang - Xtil_rang))
            loss_reg = torch.mean(0.001 * torch.abs(Z))

            loss = (
                loss_loc_pos + 
                loss_loc_txy + 
                loss_loc_vel + 
                loss_loc_ang + 
                loss_loc_rvel + 
                loss_loc_rang +
                loss_reg)
        
            # Backprop
            
            loss.backward()

            optimizer.step()
        
            # Logging
            
            writer.add_scalar('autoencoder/loss', loss.item(), i)
            
            writer.add_scalars('autoencoder/loss_terms', {
                'loc_pos': loss_loc_pos.item(),
                'loc_txy': loss_loc_txy.item(),
                'loc_vel': loss_loc_vel.item(),
                'loc_ang': loss_loc_ang.item(),
                'loc_rvel': loss_loc_rvel.item(),
                'loc_rang': loss_loc_rang.item(),
                'reg': loss_reg.item(),
            }, i)
        
        if rolling_loss is None:
            rolling_loss = loss.item()
        else:
            rolling_loss = rolling_loss * 0.99 + loss.item() * 0.01
        
        if i % 10 == 0:
            sys.stdout.write('\rIter: %7i Loss: %5.3f' % (i, rolling_loss))
        
        if i % 1000 == 0:
            generate_animation()
            network_encoder.save('encoder_'+mode+'.bin', encoder_mean_in, encoder_std_in, torch.zeros([nlatent]), torch.ones([nlatent]))
            network_decoder.save('decoder_'+mode+'.bin', torch.zeros([nlatent]), torch.ones([nlatent]), decoder_mean_out, decoder_std_out)
            torch.save(network_encoder.state_dict(), 'encoder_'+mode+'.pt')
            torch.save(network_decoder.state_dict(), 'decoder_'+mode+'.pt')
            
        scheduler.step()
            
            
    generate_animation()
    network_encoder.save('encoder_'+mode+'.bin', encoder_mean_in, encoder_std_in, torch.zeros([nlatent]), torch.ones([nlatent]))
    network_decoder.save('decoder_'+mode+'.bin', torch.zeros([nlatent]), torch.ones([nlatent]), decoder_mean_out, decoder_std_out)
    torch.save(network_encoder.state_dict(), 'encoder_'+mode+'.pt')
    torch.save(network_decoder.state_dict(), 'decoder_'+mode+'.pt')
            