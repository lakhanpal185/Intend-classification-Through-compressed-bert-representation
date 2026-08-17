import torch
import torch.utils
import torch.utils.data
from tqdm.auto import tqdm
from torch import nn
import argparse
import torch.nn.functional as F
import utils
import dataset
import os
import matplotlib.pyplot as plt

class NoiseScheduler():
    def __init__(self, num_timesteps=50, type="linear", **kwargs):
        self.num_timesteps = num_timesteps
        self.type = type

        if type == "linear":
            self.init_linear_schedule(**kwargs)
        elif type == "cosine":
            self.init_cosine_schedule(**kwargs)
        else:
            raise NotImplementedError(f"{type} scheduler is not implemented")# change this if you implement additional schedulers

        # Precompute alphas and related terms
        self.alphas = 1 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        
    def init_cosine_schedule(self, s=0.008, max_beta=0.999):
        def alpha_bar_fn(t):
            return math.cos((t + s) / (1 + s) * math.pi / 2) ** 2

        betas = []
        for i in range(self.num_timesteps):
            t1 = i / self.num_timesteps
            t2 = (i + 1) / self.num_timesteps
            ab_t1 = alpha_bar_fn(t1)
            ab_t2 = alpha_bar_fn(t2)
            beta = 1 - (ab_t2 / ab_t1)
            beta = min(beta, max_beta)
            betas.append(beta)

        self.betas = torch.tensor(betas, dtype=torch.float32)
    def add_noise(self, x_start, noise, timesteps):
        # Reshape for broadcasting
        sqrt_alpha_cumprod = self.sqrt_alphas_cumprod[timesteps].view(-1, *([1]*(x_start.dim()-1)))
        sqrt_one_minus_alpha_cumprod = self.sqrt_one_minus_alphas_cumprod[timesteps].view(-1, *([1]*(x_start.dim()-1)))
        return sqrt_alpha_cumprod * x_start + sqrt_one_minus_alpha_cumprod * noise

    def init_linear_schedule(self, beta_start, beta_end):
        """
        Precompute whatever quantities are required for training and sampling
        """
        self.betas = torch.linspace(beta_start, beta_end, self.num_timesteps, dtype=torch.float32)
        self.alphas = None

    def step(self, x_t, eps, t):
        """
        Reverse diffusion step in DDPM:
            x_{t-1} = mean + sigma * noise
    
        Args:
            x_t: current sample at time t, shape [batch_size, ...]
            eps: predicted noise at time t, shape [batch_size, ...]
            t:   integer timesteps, shape [batch_size]
    
        Returns:
            x_{t-1}: sample one step before time t
        """
        #formula implenetation
        alphas_cumprod_t       = self.alphas_cumprod[t]              # shape [batch_size]
        sqrt_alphas_cumprod_t  = torch.sqrt(alphas_cumprod_t)
        sqrt_one_minus_alphas  = torch.sqrt(1.0 - alphas_cumprod_t)
        pred_x0 = (x_t - eps * sqrt_one_minus_alphas) / sqrt_alphas_cumprod_t
    
        alphas_cumprod_t_prev  = torch.cat([torch.tensor([1.0], device=x_t.device), self.alphas_cumprod[:-1]])[t]
        beta_t                 = self.betas[t]
        var_t                  = (1.0 - alphas_cumprod_t_prev) / (1.0 - alphas_cumprod_t) * beta_t
        mean_coef1             = (torch.sqrt(alphas_cumprod_t_prev) * beta_t) / (1.0 - alphas_cumprod_t)
        mean_coef2             = torch.sqrt(self.alphas[t]) * (1.0 - alphas_cumprod_t_prev) / (1.0 - alphas_cumprod_t)
        mean                   = mean_coef1 * pred_x0 + mean_coef2 * x_t
    
        noise         = torch.randn_like(x_t)
        nonzero_mask  = (t != 0).float().view(-1, *([1] * (x_t.dim() - 1)))
        x_prev        = mean + nonzero_mask * torch.sqrt(var_t) * noise
    
        return x_prev

    def __len__(self):
        return self.num_timesteps
    
class ConditionalDDPM(nn.Module):
    def __init__(self, n_classes=2, n_dim=3, n_steps=200):
        """
        Class-dependent noise prediction network for the DDPM.
        
        Args:
            n_classes: Number of classes in the dataset.
            n_dim: Dimensionality of the data.
            n_steps: Number of steps in the diffusion process.
            hidden_dim: Number of neurons in the hidden layers.
        """
        super().__init__()  # Initialize base class
        hidden_dim=256
        self.n_classes = n_classes
        self.n_dim = n_dim
        self.n_steps = n_steps
        
        # Time embedding (learned)
        self.time_embed = nn.Embedding(n_steps, 128)
        # Class embedding (including null token)
        self.class_embed = nn.Embedding(n_classes + 1, 128)  # +1 for null token

        input_dim = n_dim + 128 + 128

        # Model layers
        num_layers = 6 
        self.fc_in = nn.Linear(input_dim, hidden_dim)
        self.hidden_layers = nn.ModuleList()
        self.activation = nn.ReLU()  # Activation function

        for _ in range(num_layers):
            self.hidden_layers.append(nn.Linear(hidden_dim, hidden_dim))

        self.fc_out = nn.Linear(hidden_dim, n_dim)

    def forward(self, x, t, y):
        """
        Args:
            x: torch.Tensor, the input data tensor [batch_size, n_dim]
            t: torch.Tensor, the timestep tensor [batch_size]
            y: torch.Tensor, the class label tensor [batch_size]
        Returns:
            torch.Tensor, the predicted noise tensor [batch_size, n_dim]
        """
        # Compute embeddings
        t_emb = self.activation(self.time_embed(t.unsqueeze(-1) if t.dim() == 1 else t))  # [batch_size, 128]
        y_emb = self.activation(self.class_embed(y))  # [batch_size, 128]
        
        # Concatenate time and class embeddings and then combine with x
        combined = torch.cat([t_emb, y_emb], dim=1)
        x_combined = torch.cat([x, combined], dim=1)
        h = self.activation(self.fc_in(x_combined))
        
        for layer in self.hidden_layers:
            h = self.activation(layer(h)) + h  # Residual connection

        return self.fc_out(h)

class ClassifierDDPM():
    """
    ClassifierDDPM implements a classification algorithm using the DDPM model
    """
    
    def __init__(self, model: ConditionalDDPM, noise_scheduler: NoiseScheduler):
        self.model = model
        self.noise_scheduler = noise_scheduler
        self.n_classes = model.n_classes
        self.device = next(model.parameters()).device

    def __call__(self, x):
        pass

    def predict(self, x):
        """
        Args:
            x: torch.Tensor, the input data tensor [batch_size, n_dim]
        Returns:
            torch.Tensor, the predicted class tensor [batch_size]
        """
        return self.predict_proba(x).argmax(dim=1)

  
    def predict_proba(self, x, num_timesteps=10):
        """
        Args:
            x: torch.Tensor, the input data tensor [batch_size, n_dim]
        Returns:
            torch.Tensor, the predicted probabilites for each class  [batch_size, n_classes]
        """
        batch_size = x.size(0)
        scores = torch.zeros(batch_size, self.n_classes, device=self.device)
        
        timesteps = torch.randint(0, len(self.noise_scheduler), (num_timesteps,))
        for t in timesteps:
            t_batch = torch.full((batch_size,), t, device=self.device)
            noise = torch.randn_like(x)
            x_t = self.noise_scheduler.add_noise(x, noise, t_batch)
            
            for y in range(self.n_classes):
                y_batch = torch.full((batch_size,), y, device=self.device)
                pred_noise = self.model(x_t, t_batch, y_batch)
                mse = F.mse_loss(pred_noise, noise, reduction='none').mean(dim=1)
                scores[:, y] -= mse  # Higher score for lower MSE
        
        # Softmax to convert scores to probabilities
        return F.softmax(scores, dim=1)

    
def train(model, noise_scheduler, dataloader, optimizer, epochs, run_name):
    p_drop=0.1 #drop prob
    model.train()
    device = next(model.parameters()).device
    for epoch in range(epochs):
        progress = tqdm(dataloader)
        for x, y in progress:
            x, y = x.to(device), y.to(device)
            
            # Label dropout for CFG
            if isinstance(model, ConditionalDDPM):
                mask = torch.rand(y.size(0), device=device) < p_drop
                y_masked = y.clone()
                y_masked[mask] = model.n_classes  # null token
            else:
                y_masked = None
            
            t = torch.randint(0, len(noise_scheduler), (x.size(0),).to(device))
            noise = torch.randn_like(x)
            x_t = noise_scheduler.add_noise(x, noise, t)
            
            # Forward pass
            if isinstance(model, ConditionalDDPM):
                pred_noise = model(x_t, t, y_masked)
            else:
                pred_noise = model(x_t, t)
            
            loss = F.mse_loss(pred_noise, noise)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            progress.set_postfix(loss=loss.item())
        torch.save(model.state_dict(), f"{run_name}/model.pth")

@torch.no_grad()
def sampleCFG(model, n_samples, noise_scheduler, guidance_scale, class_label):
    """
    Sample from the conditional model
    
    Args:
        model: ConditionalDDPM
        n_samples: int
        noise_scheduler: NoiseScheduler
        guidance_scale: float
        class_label: int

    Returns:
        torch.Tensor, samples from the model [n_samples, n_dim]
    """
    model.eval()
    device = next(model.parameters()).device
    x = torch.randn(n_samples, model.n_dim, device=device)
    
    for t_step in reversed(range(noise_scheduler.num_timesteps)):
        t = torch.full((n_samples,), t_step, device=device, dtype=torch.long)
        
        # Unconditional prediction (null token)
        y_null = torch.full((n_samples,), model.n_classes, device=device, dtype=torch.long)
        eps_uncond = model(x, t, y_null)
        
        # Conditional prediction
        y_class = torch.full((n_samples,), class_label, device=device, dtype=torch.long)
        eps_cond = model(x, t, y_class)
        
        # Combine with guidance scale(w)
        eps = eps_uncond + guidance_scale * (eps_cond - eps_uncond)
        
        # Reverse step
        x = noise_scheduler.step(x, eps, t)
    
    return x


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=['train', 'sample'], default='sample')
    parser.add_argument("--n_steps", type=int, default=None)
    parser.add_argument("--lbeta", type=float, default=0.002)
    parser.add_argument("--ubeta", type=float, default=0.02)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--n_samples", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--dataset", type=str, default = "moons")
    parser.add_argument("--seed", type=int, default = 42)
    parser.add_argument("--n_dim", type=int, default = 2)

    args = parser.parse_args()
    utils.seed_everything(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    run_name = f'exps/ddpm_{args.n_dim}_{args.n_steps}_{args.lbeta}_{args.ubeta}_{args.dataset}' # can include more hyperparams
    os.makedirs(run_name, exist_ok=True)

    #model = DDPM(n_dim=args.n_dim, n_steps=args.n_steps)
    model = ConditionalDDPM(n_dim=args.n_dim, n_steps=args.n_steps)
    noise_scheduler = NoiseScheduler(num_timesteps=args.n_steps, beta_start=args.lbeta, beta_end=args.ubeta)
    model = model.to(device)

    if args.mode == 'train':
        epochs = args.epochs
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        data_X, data_y = dataset.load_dataset(args.dataset)
        # can split the data into train and test -- for evaluation later
        data_X = data_X.to(device)
        data_y = data_y.to(device)
        dataloader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(data_X, data_y), batch_size=args.batch_size, shuffle=True)
        train(model, noise_scheduler, dataloader, optimizer, epochs, run_name)

    elif args.mode == 'sample':
        model.load_state_dict(torch.load(f'{run_name}/model.pth'))
        #samples = sample(model, args.n_samples, noise_scheduler)
        samples = sampleCFG(model, args.n_samples, noise_scheduler)
        torch.save(samples, f'{run_name}/samples_{args.seed}_{args.n_samples}.pth')
    else:
        raise ValueError(f"Invalid mode {args.mode}")