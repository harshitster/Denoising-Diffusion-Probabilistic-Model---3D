import torch
import numpy as np

class PositionalEncoding(torch.nn.Module):
    def __init__(self, d_model, n_timesteps):
        super().__init__()

        self.register_buffer('pos_table', self._get_sinusoid_encoding_table(d_model, n_timesteps))

    def _get_sinusoid_encoding_table(self, d_model, n_timesteps):
        def _get_position_angle_vec(timestep):
            return [timestep / np.power(10000, 2 * (d // 2) / d_model) for d in range(d_model)]
        
        sinusoid_table = np.array([_get_position_angle_vec(timestep) for timestep in range(n_timesteps)])
        sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])
        sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])

        return torch.FloatTensor(sinusoid_table)
    
    def forward(self, timesteps):
        positional_encodings = self.pos_table[timesteps,:]

        return positional_encodings
    
class Downsample(torch.nn.Module):
    def __init__(self, in_channels, out_channels, d_model, down_sample, n_heads, n_groups):
        super().__init__()

        self.down_sample = down_sample
        self.resnet_conv1 = torch.nn.Sequential(
            torch.nn.GroupNorm(num_groups=n_groups, num_channels=in_channels),
            torch.nn.SiLU(),
            torch.nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        )

        self.timestep_embedding_layer = torch.nn.Sequential(
            torch.nn.SiLU(),
            torch.nn.Linear(d_model, out_channels)
        )

        self.resnet_conv2 = torch.nn.Sequential(
            torch.nn.GroupNorm(num_groups=n_groups, num_channels=out_channels),
            torch.nn.SiLU(),
            torch.nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        )   

        self.attention_norm = torch.nn.GroupNorm(num_groups=n_groups, num_channels=out_channels)
        self.attention = torch.nn.MultiheadAttention(out_channels, n_heads, batch_first=True)

        self.residual_input_conv = torch.nn.Conv3d(in_channels, out_channels, kernel_size=1)
        self.downsample_conv = torch.nn.Conv3d(out_channels, out_channels, kernel_size=4, stride=2, padding=1) if self.down_sample else torch.nn.Identity()

    def forward(self, x, t_emb):
        out = x

        resnet_input = out
        out = self.resnet_conv1(out)
        out = out + self.timestep_embedding_layer(t_emb)[:, :, None, None, None]
        out = self.resnet_conv2(out)
        out = out + self.residual_input_conv(resnet_input)

        batch_size, channels, d, w, h = out.shape
        in_attn = out.reshape(batch_size, channels, d * w * h)
        in_attn = self.attention_norm(in_attn).transpose(1, 2)
        out_attn, _ = self.attention(in_attn, in_attn, in_attn)
        out_attn = out_attn.transpose(1, 2).reshape(batch_size, channels, d, w, h)
        out += out_attn

        out = self.downsample_conv(out)

        return out
    
class BottleNeck(torch.nn.Module):
    def __init__(self, in_channels, out_channels, d_model, n_heads, n_groups):
        super().__init__()

        self.resnet_conv1_layers = torch.nn.ModuleList([
            torch.nn.Sequential(
                torch.nn.GroupNorm(num_groups=n_groups, num_channels=in_channels),
                torch.nn.SiLU(),
                torch.nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
            ),
            torch.nn.Sequential(
                torch.nn.GroupNorm(num_groups=n_groups, num_channels=out_channels),
                torch.nn.SiLU(),
                torch.nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
            )
        ])

        self.timestep_embedding_layers = torch.nn.ModuleList([
            torch.nn.Sequential(
                torch.nn.SiLU(),
                torch.nn.Linear(d_model, out_channels)
            ),
            torch.nn.Sequential(
                torch.nn.SiLU(),
                torch.nn.Linear(d_model, out_channels)
            )
        ])

        self.resnet_conv2_layers = torch.nn.ModuleList([
            torch.nn.Sequential(
                torch.nn.GroupNorm(num_groups=n_groups, num_channels=out_channels),
                torch.nn.SiLU(),
                torch.nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
            ),
            torch.nn.Sequential(
                torch.nn.GroupNorm(num_groups=n_groups, num_channels=out_channels),
                torch.nn.SiLU(),
                torch.nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
            )
        ])


        self.attention_norm = torch.nn.GroupNorm(num_groups=n_groups, num_channels=out_channels)
        self.attention = torch.nn.MultiheadAttention(out_channels, n_heads, batch_first=True)
        self.residual_input_conv = torch.nn.ModuleList([
            torch.nn.Conv3d(in_channels, out_channels, kernel_size=1),
            torch.nn.Conv3d(out_channels, out_channels, kernel_size=1)
        ])

    def forward(self, x, t_emb):
        out = x

        resnet_input = out
        out = self.resnet_conv1_layers[0](out)
        out = out + self.timestep_embedding_layers[0](t_emb)[:, :, None, None, None]
        out = self.resnet_conv2_layers[0](out)
        out = out + self.residual_input_conv[0](resnet_input)

        batch_size, channels, d, w, h = out.shape
        in_attn = out.reshape(batch_size, channels, d * w * h)
        in_attn = self.attention_norm(in_attn).transpose(1, 2)
        out_attn, _ = self.attention(in_attn, in_attn, in_attn)
        out_attn = out_attn.transpose(1, 2).reshape(batch_size, channels, d, w, h)
        out += out_attn

        resnet_input = out
        out = self.resnet_conv1_layers[1](out)
        out = out + self.timestep_embedding_layers[1](t_emb)[:, :, None, None, None]
        out = self.resnet_conv2_layers[1](out)
        out = out + self.residual_input_conv[1](resnet_input)

        return out

class Upsample(torch.nn.Module):
    def __init__(self, in_channels, out_channels, d_model, up_sample, n_heads, n_groups):
        super().__init__()

        self.up_sample = up_sample
        self.resnet_conv1 = torch.nn.Sequential(
            torch.nn.GroupNorm(num_groups=n_groups, num_channels=in_channels),
            torch.nn.SiLU(),
            torch.nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        )

        self.timestep_embedding_layer = torch.nn.Sequential(
            torch.nn.SiLU(),
            torch.nn.Linear(d_model, out_channels)
        )

        self.resnet_conv2 = torch.nn.Sequential(
            torch.nn.GroupNorm(num_groups=n_groups, num_channels=out_channels),
            torch.nn.SiLU(),
            torch.nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        )

        self.attention_norm = torch.nn.GroupNorm(num_groups=n_groups, num_channels=out_channels)
        self.attention = torch.nn.MultiheadAttention(out_channels, num_heads=n_heads)

        self.residual_input_conv = torch.nn.Conv3d(in_channels=in_channels, out_channels=out_channels, kernel_size=1)
        self.up_sample_conv = torch.nn.ConvTranspose3d(in_channels, out_channels, kernel_size=4, stride=2, padding=1) if self.up_sample else torch.nn.Identity()

    def forward(self, x, skip_connection, t_emb):
        out = self.up_sample_conv(x)
        out = torch.cat([out, skip_connection], dim=1)

        resnet_input = out
        out = self.resnet_conv1(out)
        out = out + self.timestep_embedding_layer(t_emb)[:, :, None, None, None]
        out = self.resnet_conv2(out)
        out = out + self.residual_input_conv(resnet_input)

        batch_size, channels, d, w, h = out.shape
        in_attn = out.reshape(batch_size, channels, d * w * h)
        in_attn = self.attention_norm(in_attn).transpose(1, 2)
        out_attn, _ = self.attention(in_attn, in_attn, in_attn)
        out_attn = out_attn.transpose(1, 2).reshape(batch_size, channels, d, w, h)
        out += out_attn

        return out
    
class UNetConfig:
    def __init__(self):
        self.down_channels = [32, 64, 128, 256] 
        self.up_channels = [channels * 2 for channels in self.down_channels[::-1]]
        self.bottleneck_channels = [256, 256]
        self.d_model = 64
        self.down_sample = [False if i == 0 else True for i in range(len(self.down_channels) - 1)]
        self.up_sample = self.down_sample
        self.n_heads = 8
        self.n_timesteps = 1000
        self.n_groups = 8
    
class UNet(torch.nn.Module):
    def __init__(self, in_channels):
        super().__init__()

        self.config = UNetConfig()

        self.timestep_embedding_proj = torch.nn.Sequential(
            torch.nn.Linear(self.config.d_model, self.config.d_model),
            torch.nn.SiLU(),
            torch.nn.Linear(self.config.d_model, self.config.d_model)
        )

        self.conv_in = torch.nn.Conv3d(in_channels, self.config.down_channels[0], kernel_size=3, stride=1, padding=1)

        self.down_blocks = torch.nn.ModuleList()
        for i in range(len(self.config.down_channels) - 1):
            self.down_blocks.append(Downsample(
                in_channels=self.config.down_channels[i],
                out_channels=self.config.down_channels[i + 1],
                d_model=self.config.d_model,
                down_sample=self.config.down_sample[i],
                n_heads = self.config.n_heads,
                n_groups=self.config.n_groups
            ))

        self.bottleneck_blocks = torch.nn.ModuleList()
        for i in range(len(self.config.bottleneck_channels) - 1):
            self.bottleneck_blocks.append(BottleNeck(
                in_channels=self.config.bottleneck_channels[i],
                out_channels=self.config.bottleneck_channels[i + 1],
                d_model=self.config.d_model,
                n_heads = self.config.n_heads,
                n_groups=self.config.n_groups
            ))

        self.up_blocks = torch.nn.ModuleList()
        for i in range(len(self.config.up_channels)-1):
            self.up_blocks.append(Upsample(
                in_channels=self.config.up_channels[i],
                out_channels=self.config.up_channels[i + 1],
                d_model=self.config.d_model,
                up_sample=self.config.up_sample[i],
                n_heads=self.config.n_heads,
                n_groups=self.config.n_groups
            ))

        self.norm_out = torch.nn.GroupNorm(num_groups=8, num_channels=16)
        self.conv_out = torch.nn.Conv3d(16, in_channels, kernel_size=3, stride=1, padding=1)

        self.positional_encoding = PositionalEncoding(self.config.d_model, self.config.n_timesteps)

    def forward(self, x, t):
        x = self.conv_in(x)

        t_emb = self.positional_encoding(t)
        t_emb = self.timestep_embedding_proj(t_emb)

        skip_connections = []
        print('Encoder: ')
        print('Input Shape: ', end='')
        print(x.shape)
        print('Output Shapes: ')
        for down_block in self.down_blocks:
            x = down_block(x, t_emb)
            skip_connections.append(x)
            print(x.shape)

        print()
        print('-' * 50)
        print()

        print('Bottleneck: ')
        print('Input Shape: ', end='')
        print(x.shape)
        print('Output Shapes: ')
        for bottleneck_block in self.bottleneck_blocks:
            x = bottleneck_block(x, t_emb)
            print(x.shape)
        
        print()
        print('-' * 50)
        print()
            
        print('Decoder: ')
        for up_block in self.up_blocks:
            print('Input Shape: ', end='')
            print(x.shape, skip_connections[-1].shape)
            x = up_block(x, skip_connections.pop(), t_emb)
            print('Output Shape: ', end='')
            print(x.shape)
            

        x = self.norm_out(x)
        x = torch.nn.SiLU()(x)
        x = self.conv_out(x)

        return x