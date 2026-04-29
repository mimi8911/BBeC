import numpy
import numpy as np
import math
import random
import matplotlib.pyplot as plt
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("-V", type=int, default=10, help="Number of nodes (V), e.g., 10, 20, 30, 40, 100")
parser.add_argument("-structure", type=int, default=2, help="Structure index (1 or 2 or 3)")
args = parser.parse_args()

samples = {
    (100, 1): (
        np.array([0] + [i for i in range(1, 11) for _ in range(10)]),
        np.array([0, 6.9078, 2.3026, 1.6094, 1.2040, 0.9163, 0.6931, 0.5108, 0.3567, 0.2231, 0.1054])
    ),

    (100, 2): (
        np.array([0, 5, 8, 7, 7, 1, 10, 7, 2, 1, 1, 10, 9, 6, 7, 8, 10, 6, 1, 8,
                  3, 3, 5, 5, 5, 10, 3, 1, 2, 4, 5, 8, 10, 2, 9, 4, 3, 1, 6, 10,
                  6, 9, 5, 7, 8, 4, 10, 1, 2, 3, 4, 9, 6, 1, 6, 2, 3, 9, 9, 4,
                  1, 6, 7, 4, 6, 9, 7, 6, 4, 8, 6, 5, 4, 5, 2, 3, 8, 4, 10, 5,
                  8, 2, 3, 1, 7, 2, 9, 3, 5, 8, 2, 3, 4, 2, 9, 7, 8, 10, 9, 10, 7]),
        np.array([0, 6.9078, 2.3026, 1.6094, 1.2040, 0.9163, 0.6931, 0.5108, 0.3567, 0.2231, 0.1054])
    ),

    (40, 1): (
        np.array([0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8]),
        np.array([0, 6.9077, 2.3025, 1.609, 1.2039, 0.916, 0.6931, 0.5108, 0.3566])
    ),

    (40, 2): (
        np.array([0, 6, 1, 7, 7, 4, 8, 2, 5, 8, 5, 2, 3, 2, 4, 3, 1, 6, 7, 4, 3, 5, 4, 7, 1, 6, 2, 8, 1, 4, 1, 8, 6, 6, 3, 2, 5, 7, 5, 8, 3]),
        np.array([0, 6.9077, 2.3025, 1.609, 1.2039, 0.916, 0.6931, 0.5108, 0.3566])
    ),

    (40, 3): (
        np.array(
            [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
             3, 3, 3, 3, 3]),
        np.array([0, 6.9077, 2.3025, 1.609])
    ),

    (30, 1): (
        np.array([0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6]),
        np.array([0, 6.9077, 1.609, 0.916, 0.693, 0.5108, 0.2231])
    ),

    (30, 2): (
        np.array([0, 3, 5, 2, 4, 1, 6, 1, 5, 3, 2, 4, 6, 1, 3, 5, 2, 4, 6, 1, 3, 5, 2, 4, 6, 1, 3, 5, 2, 4, 6]),
        np.array([0, 6.9077, 1.609, 0.916, 0.693, 0.5108, 0.2231])
    ),

    (30, 3): (
        np.array([0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3]),
        np.array([0, 6.9077, 1.609, 0.916])
    ),

    (20, 1): (
        np.array([0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5]),
        np.array([0, 1.609, 0.916, 0.5108, 0.223, 0.1053])
    ),

    (20, 2): (
        np.array([0, 1, 5, 2, 4, 1, 3, 4, 5, 3, 2, 5, 1, 4, 3, 2, 5, 1, 4, 2, 3]),
        np.array([0, 1.609, 0.916, 0.5108, 0.223, 0.1053])
    ),

    (20, 3): (
        np.array([0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3]),
        np.array([0, 1.609, 0.916, 0.5108])
    ),

    (20, 4): (
        np.array([0, 1, 1, 4, 4, 5, 5, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3]),
        np.array([0, 1.609, 0.916, 0.5108, 0.223, 0.1053])
    ),

    (20, 5): (
        np.array([0, 2, 2, 3, 1, 5, 2, 4, 3, 2, 1, 2, 5, 3, 4, 2, 3, 2, 3, 2, 2]),
        np.array([0, 1.609, 0.916, 0.5108, 0.223, 0.1053])
    ),

    (20, 6): (
        np.array([0, 1, 6, 4, 4, 5, 5, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3]),
        np.array([0, 1.609, 0.916, 0.5108, 0.223, 0.1053])
    ),

    (10, 1): (
        np.array([0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3]),
        np.array([0, 1.609, 0.9162, 0.1053])
    ),

    (10, 2): (
        np.array([0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 3]),
        np.array([0, 1.609, 0.9162, 0.1053])
    ),

    (10, 3): (
        np.array([0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2]),
        np.array([0, 1.609, 0.9162])
    ),

    (10, 4): (
        np.array([0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]),
        np.array([0, 1.609, 0.9162, 0.1053])
    ),

    (10, 5): (
        np.array([0, 2, 3, 1, 3, 2, 1, 3, 2, 3, 2]),
        np.array([0, 1.609, 0.9162, 0.1053])
    ),
}

key = (args.V, args.structure)
if key not in samples:
    raise ValueError(f"No sample found for -V {args.V} -structure {args.structure}. Available: {list(samples.keys())}")

arr, rho = samples[key]
test_num = args.structure

np.random.seed(2025)
random.seed(2025)

I = []
J = []

G = len(arr)
G = G - 1
edge = int(G*(G-1)/2)
#print(G)
#The i-th positions in arrays I and J correspond to the two nodes of the i-th edge, respectively.
for i in range(1, G+1):
    for j in range(i+1, G+1):
        I.append(i)
        J.append(j)
I = numpy.array(I)
J = numpy.array(J)
lambda_value = 1e-8
identity_matrix = np.eye(edge) * lambda_value
print(len(I))

count_zero = 0

S = 632

zero = np.zeros(edge)
matrix = numpy.zeros((edge, edge))
for i in range(edge):
    for j in range(edge):
        if arr[I[i]] == arr[J[i]] and arr[I[j]] == arr[J[j]] and arr[I[i]] == arr[I[j]]:
            matrix[i, j] = math.exp(-rho[arr[I[i]]])
            print("the edge is ", I[i], J[i], I[j], J[j])
        else:
            matrix[i, j] = rho[arr[0]]
            count_zero += 1


X = np.random.multivariate_normal(zero, matrix + identity_matrix, S)
#X = np.random.multivariate_normal(zero, matrix, S)
print(X)

save_file_name = str(len(arr)-1) + '_' + str(test_num) + "_simulation_data"
print(save_file_name)

np.savez('./simulation_data/' + save_file_name, I=I, J=J, X=X, mat=matrix, community=arr, S=S, lambda_value=lambda_value, rho=rho, test_num=test_num)
data = np.load('./simulation_data/' + save_file_name + '.npz')

I = data['I']

J = data['J']

X = data['X']

ans = data['mat']

arr = data['community']

rho = data['rho']

print(I,'\n',J,'\n', X,'\n',ans, '\n', arr, "\n", rho)
print(count_zero)