import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import time
from datetime import datetime

import torch.nn as nn
import torch.optim as optim
import torch
import torch.nn.functional as F

from scipy.stats import genextreme

import ot # for sliced_wasserstein

from IPython.core.display import HTML
from IPython import display as Idisplay

from PIL import Image

import contextlib
import sys
import io

# GAN
class Generator(nn.Module):  # Build a 2 ReLU Hidden Layer with 10 neurons each
    def __init__(self, input_dim, output_dim):
        super(Generator, self).__init__()
        self.input_dim = input_dim  # latent dimension
        self.output_dim = output_dim  # data dimension

        self.fc1 = nn.Linear(self.input_dim, 10) # first hidden layer
        self.fc2 = nn.Linear(10, 10) # second hidden layer
        self.output_layer = nn.Linear(10, self.output_dim)
        return

    def forward(self, Z):
        h1 = torch.relu(self.fc1(Z))
        h2 = torch.relu(self.fc2(h1))
        return self.output_layer(h2)

class Discriminator(nn.Module):  # Build a 3 ReLU Hidden Layer with respectively 30, 10, 30 neurons
    def __init__(self, input_dim):
        super(Discriminator, self).__init__()
        self.input_dim = input_dim  # data dimension

        self.fc1 = nn.Linear(self.input_dim, 30) # first hidden layer
        self.fc2 = nn.Linear(30, 10) # second hidden layer
        self.fc3 = nn.Linear(10, 30) # third hidden layer
        self.output_layer = nn.Linear(30, 1)
        return

    def forward(self, X):
        h1 = torch.relu(self.fc1(X))
        h2 = torch.relu(self.fc2(h1))
        h3 = torch.relu(self.fc3(h2))
        return torch.sigmoid(self.output_layer(h3))

class GAN(nn.Module):
    def __init__(self, dim_data, latent_dim, lrD=1e-4, lrG=1e-4, **kwargs):
        super(GAN, self).__init__()

        torch.manual_seed(123)
        self.device = self.get_device()
        now = datetime.now()
        self.model_filename = now.strftime("%Y-%m-%d_%H-%M-%S")

        self.dim_data = dim_data
        self.latent_dim = latent_dim
        self.lrG = lrG
        self.lrD = lrD

        # Init the NNs and convert them to the approriate device
        self.generator = Generator(latent_dim, dim_data).to(self.device)
        self.discriminator = Discriminator(dim_data).to(self.device)

        self.optimizerG = torch.optim.Adam(self.generator.parameters(), lr=lrG)
        self.optimizerD = torch.optim.Adam(self.discriminator.parameters(), lr=lrD)

        return

    # TRAINING
    # ===================
    def train(self, data_train, n_epochs, batch_size, k_train_D=1, verbose=10):
        torch.manual_seed(123)
        
        self.generator.to(self.device)
        self.discriminator.to(self.device)

        noise_eval = torch.rand(data_train.shape[0], self.latent_dim, device=self.device)  # fix the noise for evaluation
        data_eval = data_train.clone()  # use the same validation and training set

        trainset = torch.utils.data.DataLoader(data_train, 
                                               batch_size=batch_size, 
                                               shuffle=True,
                                               worker_init_fn=np.random.seed(0))

        best_metric = float('inf')
        best_model_state = None

        for epoch in range(1, n_epochs + 1):
            for X_train in trainset:
                X_train = X_train.to(self.device) # convert data to the device

                # Train Discriminator: maximize log(D(x)) + log(1 - D(G(z)))
                # ----------------------------------------------------------
                for _ in range(k_train_D):
                    noise = torch.rand(batch_size, self.latent_dim, device=self.device)  # uniform U[0,1)

                    self.discriminator.zero_grad()
                    generated_data = self.generator(noise)
                    real_output = self.discriminator(X_train)
                    fake_output = self.discriminator(generated_data)
                    lossD = self.discriminator_loss(real_output, fake_output) # compute the loss of the Discriminator
                    lossD.backward()  # compute gradient dL/dD
                    self.optimizerD.step()  # update the weights of the Discriminator

                # Train Generator: maximize log( D(G(z)))
                # ---------------------------------------
                noise = torch.rand(batch_size, self.latent_dim, device=self.device)

                self.generator.zero_grad()
                generated_data = self.generator(noise)
                fake_output = self.discriminator(generated_data)
                lossG = self.generator_loss(fake_output) # compute the loss of the Generator
                lossG.backward() # compute gradient dL/dG
                self.optimizerG.step() # update the weights of the Generator

            if epoch % verbose == 0:  # action every verbose epochs
                start_time = time.time()
                #self.save_checkpoint(data_valid, noise_valid, epoch, Zkend_real)
                time_epoch = (time.time() - start_time) / verbose

                # Evaluation on the entire Dataset
                lossD, lossG, E_DX, E_DGZ, sliced_w = self.evaluation(data_eval, noise_eval)
                if sliced_w < best_metric:
                    best_metric = sliced_w
                    best_model_state = self.state_dict()

                print("Epoch {} ({:.2f} sec): Loss G={:.4f} | Loss D={:.4f} | E[D(x)]={:.4f} | E[D(G(Z))]={:.4f} |".format(
                    epoch, time_epoch, lossG.detach().numpy(), lossD.detach().numpy(), 
                    E_DX.detach().numpy(), E_DGZ.detach().numpy()), f"sliced_W={sliced_w},")
        self.load_state_dict(best_model_state);
        return best_metric


    def discriminator_loss(self, real_output, fake_output):
        # Take advantage of the Binary Cross Entropy
        # https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.binary_cross_entropy.html
        real_loss = F.binary_cross_entropy(input=real_output, target=torch.ones_like(real_output, device=self.device))  #  - log(D(x))
        fake_loss = F.binary_cross_entropy(input=fake_output, target=torch.zeros_like(fake_output, device=self.device))  # - log(1 - D(G(z)))

        total_loss = real_loss + fake_loss
        return total_loss

    def generator_loss(self, fake_output):
        # Take advantage of the Binary Cross Entropy
        # https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.binary_cross_entropy.html
        return F.binary_cross_entropy(input=fake_output, target=torch.ones_like(fake_output, device=self.device))  # - log(D(G(z)))
        

    def simulate(self, noise=None, n_data=None, seed=0):
        if noise is None:
            torch.manual_seed(seed)
            noise = torch.rand((n_data, self.latent_dim), device=self.device)
        return self.generator(noise).cpu()

    def evaluation(self, X, Z):
        with torch.no_grad():  # operations without impacting the computation of the gradient
            self.generator.eval() # make model in evaluation stage
            self.discriminator.eval() # make model in evaluation stage

            Xgen = self.generator(Z)

            # Discriminator output
            DX = self.discriminator(X) # proba of real data
            DGZ = self.discriminator(Xgen) # proba of fake data
            
            D_loss = self.discriminator_loss(DX, DGZ)
            G_loss = self.generator_loss(DGZ)

            E_DX = torch.mean(DX) # E[D(X)]
            E_DGZ = torch.mean(DGZ) # E[D(G(Z))]
            sliced_w = ot.sliced_wasserstein_distance(X, Xgen)
            
        return D_loss, G_loss, E_DX, E_DGZ, sliced_w

        

    @staticmethod
    def get_device():
        """ Run on CPU or GPU mode"""
        if torch.cuda.is_available():
            return torch.device("cuda:0")  # on GPU
        else:
            return torch.device("cpu")  # on CPU
        

class cGenerator(nn.Module):  # TODO Build a 2 ReLU Hidden Layer with 10 neurons each
    def __init__(self, input_dim, output_dim):
        super(cGenerator, self).__init__()
        self.input_dim = input_dim  # latent dimension
        self.output_dim = output_dim  # data dimension

        self.fc1 = nn.Linear(self.input_dim, 10) # first hidden layer
        self.fc2 = nn.Linear(10, 10) # second hidden layer
        self.output_layer = nn.Linear(10, self.output_dim)
        return

    def forward(self, Z, Y):
        ZY = torch.concat([Z,Y], dim=-1)
        h1 = torch.relu(self.fc1(ZY))
        h2 = torch.relu(self.fc2(h1))
        return self.output_layer(h2)

class cDiscriminator(nn.Module):  # TODO Build a 3 ReLU Hidden Layer with respectively 30, 10, 30 neurons
    def __init__(self, input_dim):
        super(cDiscriminator, self).__init__()
        self.input_dim = input_dim  # data dimension

        self.fc1 = nn.Linear(self.input_dim, 30) # first hidden layer
        self.fc2 = nn.Linear(30, 10) # second hidden layer
        self.fc3 = nn.Linear(10, 30) # third hidden layer
        self.output_layer = nn.Linear(30, 1)
        return

    def forward(self, X, Y):
        XY = torch.concat([X,Y], dim=-1)
        h1 = torch.relu(self.fc1(XY))
        h2 = torch.relu(self.fc2(h1))
        h3 = torch.relu(self.fc3(h2))
        return torch.sigmoid(self.output_layer(h3))

# CONDITIONAL GAN
class cGAN(nn.Module):
    def __init__(self, dim_data, dim_cond, latent_dim, lrD=1e-4, lrG=1e-4, **kwargs):
        super(cGAN, self).__init__()

        torch.manual_seed(123)
        self.device = self.get_device()
        now = datetime.now()
        self.model_filename = now.strftime("%Y-%m-%d_%H-%M-%S")

        self.dim_data = dim_data
        self.dim_cond = dim_cond # dimension of the conditional variable
        self.latent_dim = latent_dim
        self.lrG = lrG
        self.lrD = lrD

        # Init the NNs and convert them to the approriate device
        self.generator = cGenerator(latent_dim+dim_cond, dim_data).to(self.device)
        self.discriminator = cDiscriminator(dim_data+dim_cond).to(self.device)

        self.optimizerG = torch.optim.Adam(self.generator.parameters(), lr=lrG)
        self.optimizerD = torch.optim.Adam(self.discriminator.parameters(), lr=lrD)

        return

    # TRAINING
    # ===================
    def train(self, data_train, n_epochs, batch_size, k_train_D=1, verbose=10):
        torch.manual_seed(123)
        
        self.generator.to(self.device)
        self.discriminator.to(self.device)

        noise_eval = torch.rand(data_train.shape[0], self.latent_dim, device=self.device)  # fix the noise for evaluation
        data_eval = data_train.clone()  # use the same validation and training set

        trainset = torch.utils.data.DataLoader(data_train, 
                                               batch_size=batch_size, 
                                               shuffle=True,
                                               worker_init_fn=np.random.seed(0))
        
        best_metric = float('inf')
        best_model_state = None

        for epoch in range(1, n_epochs + 1):            
            for Xy_train in trainset:
                X_train = Xy_train[:, :self.dim_data].to(self.device) # convert data to the device
                y_train = Xy_train[:, self.dim_data:self.dim_data+self.dim_cond].to(self.device) # convert data to the device

                # Train Discriminator: maximize log(D(x)) + log(1 - D(G(z)))
                # ----------------------------------------------------------
                for _ in range(k_train_D):
                    noise = torch.rand(X_train.size()[0], self.latent_dim, device=self.device)  # uniform U[0,1)
                    self.discriminator.zero_grad()
                    generated_data = self.generator(noise, y_train)
                    real_output = self.discriminator(X_train, y_train)
                    fake_output = self.discriminator(generated_data, y_train)
                    lossD = self.discriminator_loss(real_output, fake_output) # compute the loss of the Discriminator
                    lossD.backward()  # compute gradient dL/dD
                    self.optimizerD.step()  # update the weights of the Discriminator

                # Train Generator: maximize log( D(G(z)))
                # ---------------------------------------
                noise = torch.rand(X_train.size()[0], self.latent_dim, device=self.device)
                self.generator.zero_grad()
                generated_data = self.generator(noise, y_train)
                fake_output = self.discriminator(generated_data, y_train)
                lossG = self.generator_loss(fake_output) # compute the loss of the Generator
                lossG.backward() # compute gradient dL/dG
                self.optimizerG.step() # update the weights of the Generator

            if epoch % verbose == 0:  # action every verbose epochs
                start_time = time.time()
                time_epoch = (time.time() - start_time) / verbose

                # Evaluation on the entire Dataset
                lossD, lossG, E_DX, E_DGZ, sliced_w = self.evaluation(data_eval, noise_eval)
                if sliced_w < best_metric:
                    best_metric = sliced_w
                    best_model_state = self.state_dict()
                
                print("Epoch {} ({:.2f} sec): Loss G={:.4f} | Loss D={:.4f} | E[D(x)]={:.4f} | E[D(G(Z))]={:.4f} |".format(
                    epoch, time_epoch, lossG.detach().numpy(), lossD.detach().numpy(), 
                    E_DX.detach().numpy(), E_DGZ.detach().numpy()), f"sliced_W={sliced_w},")
        self.load_state_dict(best_model_state);
        return best_metric


    def discriminator_loss(self, real_output, fake_output):
        # Take advantage of the Binary Cross Entropy
        # https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.binary_cross_entropy.html
        real_loss = F.binary_cross_entropy(input=real_output, target=torch.ones_like(real_output, device=self.device))  #  - log(D(x))
        fake_loss = F.binary_cross_entropy(input=fake_output, target=torch.zeros_like(fake_output, device=self.device))  # - log(1 - D(G(z)))

        total_loss = real_loss + fake_loss
        return total_loss

    def generator_loss(self, fake_output):
        # Take advantage of the Binary Cross Entropy
        # https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.binary_cross_entropy.html
        return F.binary_cross_entropy(input=fake_output, target=torch.ones_like(fake_output, device=self.device))  # - log(D(G(z)))


    def simulate(self, noise=None, n_data=None, Y=None, seed=0):
        if noise is None:
            torch.manual_seed(seed)
            noise = torch.rand((n_data, self.latent_dim), device=self.device)
        return self.generator(noise, Y).cpu()

    def evaluation(self, Xy, Z):
        with torch.no_grad():  # operations without impacting the computation of the gradient
            self.generator.eval() # make model in evaluation stage
            self.discriminator.eval() # make model in evaluation stage
            
            X = Xy[:, :self.dim_data]
            y = Xy[:, self.dim_data:self.dim_data+self.dim_cond]

            Xgen = self.generator(Z, y)
            
            # Discriminator output
            DX = self.discriminator(X, y) # poba of real data
            DGZ = self.discriminator(Xgen, y) # proba of fake data
            
            D_loss = self.discriminator_loss(DX, DGZ)
            G_loss = self.generator_loss(DGZ)

            E_DX = torch.mean(DX) # E[D(X)]
            E_DGZ = torch.mean(DGZ) # E[D(G(Z))]
            sliced_w = ot.sliced_wasserstein_distance(X, Xgen)
            
        return D_loss, G_loss, E_DX, E_DGZ, sliced_w


    @staticmethod
    def get_device():
        """ Run on CPU or GPU mode"""
        if torch.cuda.is_available():
            return torch.device("cuda:0")  # on GPU
        else:
            return torch.device("cpu")  # on CPU
        
# PLOTS

def plot_QQ(data, name):
    shape_c, loc_c, scale_c = genextreme.fit(data)
    print(shape_c, loc_c, scale_c)

    plt.figure(figsize=(12, 5))
    x = np.linspace(min(data)-1, max(data)+5, 100)

    plt.subplot(1, 2, 1)

    plt.hist(data, bins=50, density=True, alpha=0.6, label="Monthly maxima")
    pdf = genextreme.pdf(x, shape_c, loc_c, scale_c)
    plt.plot(x, pdf, 'r-', label='GEV fit')

    # Add title and labels
    plt.title(f'Histogram for {name}')
    plt.xlabel('Value')
    plt.ylabel('Frequency')

    # quantile-quantile plot
    empirical_q = np.sort(data)
    prob = np.arange(1, len(data)+1) / (len(data)+1)
    theoretical_q = genextreme.ppf(prob, shape_c, loc_c, scale_c)

    plt.subplot(1, 2, 2)
    plt.plot(empirical_q, theoretical_q, 'o', color='blue', label='GEV')
    plt.plot(empirical_q, empirical_q, 'r-', lw=2, label='y=x line')

    plt.xlabel('Empirical quantiles')
    plt.ylabel('Theoretical quantiles')
    plt.title(f'QQ-plot for {name}')
    plt.legend()
    plt.grid(True)
    plt.show()

def wasserstein_1d(X, Xgen):
    """Compute the 1-d Wassertein distance"""
    return np.mean(np.abs(X-Xgen))

def plot_marginals_1d(X_both, Xgen_both):
    fig, axes = plt.subplots(ncols=2, figsize=(12, 5))
    axes[0].scatter(np.sort(X_both[:, 0]), np.sort(Xgen_both[:, 0]))
    axes[0].plot(np.sort(X_both[:, 0]), np.sort(X_both[:, 0]), linestyle='--', color='black')
    axes[0].set_xlabel('Observations')
    axes[0].set_ylabel('Simulations')
    w1_ref = wasserstein_1d(np.sort(X_both[:, 0]), np.sort(Xgen_both[:, 0]))  # scaled by 100
    axes[0].set_title(f'Reference Station. W1={w1_ref:.2f}')

    axes[1].scatter(np.sort(X_both[:, 1]), np.sort(Xgen_both[:, 1]))
    axes[1].plot(np.sort(X_both[:, 1]), np.sort(X_both[:, 1]), linestyle='--', color='black')
    axes[1].set_xlabel('Observations')
    axes[1].set_ylabel('Simulations')
    w1_closest = wasserstein_1d(np.sort(X_both[:, 1]), np.sort(Xgen_both[:, 1]))  # scaled by 100
    axes[1].set_title(f'Closest Station. W1={w1_closest:.2f}')
    fig.suptitle('Marginals', size=15)

def kendallZ(arr):
    """
    Compute Z_i for the Kendall function
    Parameters
    ----------
    arr: ndarray (n_data, dims)
        quantiles

    Returns
    -------
    ndarray (n_data,)
        [Z_1, ..., Z_n]

    Maths
    ----
    Z_i = \frac{1}{n-1}\sum_{j\neq i}^n\mathbb 1\left\{ X^1_j < X^1_i,\dots, X^{d}_j < X^{d}_i \right\}
    """
    n_data = arr.shape[0]
    indexes_i = np.linspace(0, n_data-1, n_data, dtype=int)
    def _indicator(idx_i):
        mask_j = np.ones(n_data, dtype=bool)
        mask_j[idx_i] = 0  # condition i\neq j
        X_i = arr[idx_i, :].reshape(1, -1)
        X_j = arr[mask_j, :]

        return np.all(X_j < X_i, axis=1).sum()

    output_sum = list(map(_indicator, indexes_i))
    return np.array(output_sum) / (n_data - 1)

def empirical_cdf(X, x):
    """Compute the empirical cdf P(X<=x)"""
    return np.mean(X <= x)

def plot_kendall(X_both, Xgen_both):
    t = np.linspace(0, 1, 10000)
    Zkend_real = kendallZ(X_both)
    kf_real = [empirical_cdf(Zkend_real, _t) for _t in np.sort(t)]
    Zkend_gen = kendallZ(Xgen_both)
    kf_gen = [empirical_cdf(Zkend_gen, _t) for _t in np.sort(t)]
    ake = np.mean(np.abs(np.sort(Zkend_real) - np.sort(Zkend_gen)))

    kendall_real = stats.kendalltau(X_both[:,0], X_both[:,1])[0]
    kendall_gen = stats.kendalltau(Xgen_both[:,0], Xgen_both[:,1])[0]
    print('Kendall tau on the observations: ', kendall_real)
    print('Kendall tau on the simulations: ', kendall_gen)

    plt.figure(figsize=(9, 6))
    plt.plot(t, t-kf_real, label=r'real $K_n$')
    plt.plot(t, t-kf_gen, label=r'gen $K_n$')
    plt.plot(t, t*np.log(t), label='indep.', linestyle='--', color='black')
    #plt.plot(t, t-1, label='Frechet lower', linestyle='--', color='magenta') # negative dependence

    plt.legend()
    _=plt.title(r'$t\mapsto t-\hat K_n(t) \quad | \quad \rm AKE = {:.3f}$'.format(ake))

def plot_joint_scatter(X_both, Xgen_both):
    plt.figure(figsize=(9,6))
    plt.scatter(X_both[:, 0], X_both[:, 1], label='real', edgecolors='black', alpha=0.7)
    plt.scatter(Xgen_both[:, 0], Xgen_both[:, 1], label='simulations', edgecolors='black')
    plt.legend()
    plt.title('Joint distribution')

def plot_histo(X_ref, Xgen_ref):
    histo_real, bins_real = np.histogram(X_ref, bins=50)
    histo_fake, bins_fake = np.histogram(Xgen_ref.detach().numpy(), bins=50)

    plt.figure(figsize=(9,6))
    plt.bar(bins_real[:-1], histo_real , width=np.diff(bins_real),edgecolor='black', color='skyblue', alpha=0.5, label='real data')
    plt.bar(bins_fake[:-1], histo_fake , width=np.diff(bins_fake),edgecolor='black', color='C3', alpha=0.5, label='fake data')

    plt.legend()
    #sns.displot(Xgen.detach().numpy(), label='fake')
    plt.title('Data distribution')

def test_station_cGAN(cgan, name, n_sims, stations_df, loc_rain, scale_rain):
    station_coords = stations_df.loc[stations_df['name'] == name, ['name', 'alt', 'lat', 'long']].to_dict(orient='records')[0]
    tensor_coords_norm = torch.tensor(
        [
            (station_coords["lat"]-loc_rain["Lat"] )/ scale_rain["Lat"],
            (station_coords["long"]-loc_rain["Lon"] )/ scale_rain["Lon"],
            (station_coords["alt"]-loc_rain["Alt"] )/ scale_rain["Alt"],
        ], dtype=torch.float32
    )
    Xcoords = tensor_coords_norm.unsqueeze(0).repeat(n_sims, 1)
    Xgen = cgan.simulate(n_data=n_sims, Y=Xcoords, seed=np.random.randint(1, 999999)).detach().numpy() * scale_rain["Value"] + loc_rain["Value"]

    return Xgen

def evaluate_test_station_cGAN(custom_station, monthly_max_all, cgan_rain, stations_df, loc_rain, scale_rain, n=100):
    n_sim_custom = monthly_max_all[custom_station].count() # number of non NaNs values
    Wdis = []
    means = []
    stds = []
    W1 = []
    for _ in range(n):
        Xgen_cGAN_custom = test_station_cGAN(cgan_rain, custom_station, n_sim_custom, stations_df, loc_rain, scale_rain)
        means.append(Xgen_cGAN_custom.mean())
        stds.append(Xgen_cGAN_custom.std())
        Wdis.append(ot.sliced_wasserstein_distance(monthly_max_all[custom_station].dropna().values[:,None], Xgen_cGAN_custom))
        W1.append(wasserstein_1d(monthly_max_all[custom_station].dropna().values[:,None], Xgen_cGAN_custom))

    mean_of_means = sum(means)/len(means)
    mean_of_stds = sum(stds)/len(stds)
    mean_of_Wdis = sum(Wdis)/len(Wdis)
    mean_of_W1 = sum(W1)/len(W1)

    mean_real = monthly_max_all[custom_station].dropna().values.mean()
    std_real = monthly_max_all[custom_station].dropna().values.std()

    result_dict = {
        'mean_of_means': mean_of_means,
        'mean_of_stds': mean_of_stds,
        'mean_of_Wdis': mean_of_Wdis,
        'mean_of_W1': mean_of_W1,
        'mean_real': mean_real,
        'std_real': std_real
    }
    return result_dict