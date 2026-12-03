#dependencies
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

#load data
data = pd.read_csv("data.csv")
print(data.head)

#preprocess
offense = data["Yards Gained"].to_numpy()
defense = data["Yards Allowed"].to_numpy()
wins = data["Wins"].tolist()
offense = offense.astype(float)
defense = defense.astype(float)
netyrds = offense-defense
## Standardize Yards
mymean = np.mean(netyrds)
std = np.std(netyrds)

netyrds = (netyrds - mymean)/std
#Learning 


learning_rates = [0.001, 0.01, 0.1, 0.5, 1,3 ]

iterations = 1000
m = len(wins)

# Store cost histories
all_costs = {}

for alpha in learning_rates:

    # Reset parameters for each experiment
    beta0 = 8
    beta1 = 3

    cost_history = []

    for i in range(iterations):

        predictions = beta0 + beta1 * netyrds

        error = predictions - wins

        d_theta0 = (1/m) * np.sum(error)
        d_theta1 = (1/m) * np.sum(error * netyrds)

        # Update parameters
        beta0 -= alpha * d_theta0
        beta1 -= alpha * d_theta1

        # Calculate updated cost
        predictions = beta0 + beta1 * netyrds
        error = predictions - wins

        cost = (1/(2*m)) * np.sum(error**2)

        cost_history.append(cost)

    all_costs[alpha] = cost_history


# Plot all learning rates
for alpha, costs in all_costs.items():

    plt.plot(costs, label=f"Alpha = {alpha}")

plt.xlabel("Iterations")
plt.ylabel("Cost")
plt.title("Gradient Descent: High learning rate")
plt.legend()
plt.show()