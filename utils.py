import torch
import numpy as np
import os
from tqdm import tqdm

from kernel import Kernel
from unet import UNet

class Diffusion:
    def __init__(self):
        self.n_timesteps = None
        self.beta_start = None
        self.beta_end = None
        self.schedule_type = None
        self.in_channels = None

        self.model = UNet(self.in_channels)
        self.kernel = Kernel(self.n_timesteps, self.beta_start, self.beta_end)

class Train(Diffusion):
    def __init__(self):
        super(Diffusion, self).__init__()

        self.n_epochs = None
        self.optimizer = None
        self.loss_funtion = None
        self.learning_rate = None

        self.checkpoint_dir = None
        self.snapshot_freq = None

    def train(self, data_loader, load_states=None):
        self.optimizer = self.optimizer(self.model.parameters(), lr=self.learning_rate)

        if load_states is not None:
            states = torch.load(load_states)
            self.model.load_state_dict(states['model_states'])
            self.optimizer.load_states_dict(states['optimizer_steps'])

        for epoch in range(1, self.n_epochs + 1):
            losses = []
            for batch_data in data_loader:
                noise = torch.rand_like(batch_data) 
                t = torch.randint(0, self.n_timesteps, (batch_data.size(0), ))

                noised = self.kernel.noise(batch_data, noise, t)
                noise_pred = self.model(noised, t)

                loss = self.loss_funtion(noise_pred, noise)
                losses.append(loss.item())
                
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

            print('Finished epoch:{} | Loss : {:.4f}'.format(epoch, np.mean(losses)))
            
            if (epoch % self.snapshot_freq == 0):
                states = {
                    'model_states': self.model.state_dict(),
                    'optimizer_states': self.optimizer.state_dict()
                }
                file_name = 'states_{}'.format(epoch)
                torch.save(states, os.path.join(self.checkpoint_dir, file_name))

class Sample(Diffusion):
    def __init__(self):
        super(Diffusion, self).__init__()

        load_states = None
        self.states = torch.load(load_states)
        self.model.load_state_dict(self.states['model_states'])
        self.optimizer.load_state_dict(self.states['optimizer_states'])

    def sample(self, sample_size):
        # sample_size -> (b, c, d, w, h)
        xt = torch.randn(sample_size)

        raw_outputs = []
        self.model.eval()
        for i in tqdm(reversed(range(self.n_timesteps))):
            t = torch.as_tensor(i).unsqueeze(0)
            noise_pred = self.model(xt, t)

            xt, x0_pred = self.kernel.denoise(xt, noise_pred, t)
            
            ims = torch.clamp(xt, -1., 1.).detach()
            ims = (ims + 1) / 2
            raw_outputs.append(ims)

        return raw_outputs