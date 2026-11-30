# CLASSES
# Define custom classes in this file.

import copy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class FullyConnectedNeuralNetwork:
    """
    Fully connected neural network (PyTorch) with a scikit-learn-like API
    (fit / predict), following the Unit 6 workflow.

    Inputs and outputs are standardized separately. The loss is MSE on the
    standardized targets so that no target dominates because of its scale.
    The weights from the epoch with the lowest validation loss are restored.
    """

    def __init__(self, hidden_layers=(32, 16), activation="relu",
                 learning_rate=0.001, batch_size=32, weight_decay=0.01,
                 epochs=100, valid_frac=0.2, random_state=0, verbose=False,
                 n_threads=1):
        self.hidden_layers = tuple(hidden_layers)
        self.activation = activation
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.valid_frac = valid_frac
        self.random_state = random_state
        self.verbose = verbose
        self.n_threads = n_threads

        self.model = None
        self.loss_fn = None
        self.optimizer = None
        self.scaler_x = None
        self.scaler_y = None
        self.history_ = []  # one dict per epoch (for learning curves)
        self.best_epoch_ = None

    # ------------------------------------------------------------------
    def build_model(self, n_features, n_targets):
        # Define the activation function
        valid_activations = {"sigmoid": nn.Sigmoid, "tanh": nn.Tanh,
                             "relu": nn.ReLU, "leakyrelu": nn.LeakyReLU}
        nn_Activation = valid_activations[self.activation]

        seq_stack = []
        n_nodes_in = n_features

        # Add hidden layers with activation function
        for n_nodes_out in self.hidden_layers:
            seq_stack.append(nn.Linear(n_nodes_in, n_nodes_out))
            seq_stack.append(nn_Activation())
            n_nodes_in = n_nodes_out

        # Output layer is linear because this is a regression model
        seq_stack.append(nn.Linear(n_nodes_in, n_targets))

        # Create the model
        self.model = nn.Sequential(*seq_stack)

        # Define the loss function
        self.loss_fn = nn.MSELoss()

        # Initialize the optimizer
        self.optimizer = torch.optim.AdamW(self.model.parameters(),
                                           lr=self.learning_rate,
                                           weight_decay=self.weight_decay)

    def train_iteration(self, dataloader_train):
        loss_sum = 0.0
        n_samples = 0

        # Switch the model to training mode
        self.model.train()

        # Iterate over the batches created by the dataloader
        for x_batch_train, y_batch_train in dataloader_train:
            # Make a prediction on one batch
            y_batch_pred = self.model(x_batch_train)

            # Calculate the loss of one batch
            loss_batch = self.loss_fn(y_batch_pred, y_batch_train)

            # Compute gradients and update network weights
            loss_batch.backward()
            self.optimizer.step()
            self.optimizer.zero_grad()

            # Accumulate the batch losses
            batch_size = x_batch_train.shape[0]
            loss_sum += loss_batch.item() * batch_size
            n_samples += batch_size

        # Overall loss of this epoch
        loss_train = loss_sum / n_samples

        return loss_train

    def valid_iteration(self, x_valid, y_valid):
        # Switch the model to evaluation mode
        self.model.eval()

        # Disable gradient tracking during prediction
        with torch.no_grad():
            y_pred = self.model(x_valid)
            loss = self.loss_fn(y_pred, y_valid)

        # Convert PyTorch tensor to Python float
        loss_valid = loss.item()

        return loss_valid

    # ------------------------------------------------------------------
    def fit(self, x, y):
        torch.set_num_threads(self.n_threads)
        torch.manual_seed(self.random_state)

        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        n_features, n_targets = x.shape[1], y.shape[1]

        # Step 1: Split into training and validation sets
        x_train, x_valid, y_train, y_valid = train_test_split(
            x, y, test_size=self.valid_frac, random_state=self.random_state)

        # Step 2: Standardize inputs and outputs separately (fit on train only)
        self.scaler_x = StandardScaler()
        self.scaler_y = StandardScaler()
        self.scaler_x.fit(x_train)
        self.scaler_y.fit(y_train)
        x_train = self.scaler_x.transform(x_train)
        x_valid = self.scaler_x.transform(x_valid)
        y_train = self.scaler_y.transform(y_train)
        y_valid = self.scaler_y.transform(y_valid)

        # Step 3: Convert NumPy arrays to PyTorch tensors
        x_train = torch.tensor(x_train, dtype=torch.float32)
        y_train = torch.tensor(y_train, dtype=torch.float32)
        x_valid = torch.tensor(x_valid, dtype=torch.float32)
        y_valid = torch.tensor(y_valid, dtype=torch.float32)

        # Step 4: DataLoader shuffles and batches the training set each epoch
        generator = torch.Generator().manual_seed(self.random_state)
        dataset_train = TensorDataset(x_train, y_train)
        dataloader_train = DataLoader(dataset_train, batch_size=self.batch_size,
                                      shuffle=True, generator=generator)

        # Step 5: Build the model and initialize the optimizer
        self.build_model(n_features, n_targets)

        # Step 6: Train for the specified number of epochs
        best_loss_valid = None
        best_model_state = None
        self.history_ = []
        for epoch in range(1, self.epochs + 1):
            loss_train = self.train_iteration(dataloader_train)
            loss_valid = self.valid_iteration(x_valid, y_valid)
            self.history_.append({"epoch": epoch, "loss_train": loss_train,
                                  "loss_valid": loss_valid})

            # Save the model weights whenever validation loss improves
            if (best_loss_valid is None) or (loss_valid < best_loss_valid):
                best_loss_valid = loss_valid
                best_model_state = copy.deepcopy(self.model.state_dict())
                self.best_epoch_ = epoch

            if self.verbose:
                print(f"Epoch: {epoch:5d} | Loss (Train): {loss_train:10.3f} "
                      f"| Loss (Valid): {loss_valid:10.3f}")

        # Step 7: Recreate the model and restore the best-epoch weights
        self.build_model(n_features, n_targets)
        self.model.load_state_dict(best_model_state)

        return self

    def predict(self, x):
        # Standardize the raw input data
        x = self.scaler_x.transform(np.asarray(x, dtype=float))

        # Convert the NumPy array to a PyTorch tensor
        x = torch.tensor(x, dtype=torch.float32)

        # Switch model to evaluation mode, disable gradient tracking
        self.model.eval()
        with torch.no_grad():
            y_pred = self.model(x)

        # Convert the PyTorch tensor to a NumPy array
        y_pred = y_pred.numpy(force=True)

        # Convert the standardized predictions back to the original target scale
        y_pred = self.scaler_y.inverse_transform(y_pred)

        return y_pred