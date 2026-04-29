import scipy.io as sio
import numpy as np
import numpy as cp
from scipy.spatial.distance import pdist, squareform
from scipy.stats import multivariate_normal
import os
import matplotlib.pyplot as plt
import math
from tqdm import tqdm
#import cupy as cp
import random
import scipy.stats as stats
import seaborn as sns
import math
from collections import defaultdict
import sys
import argparse
from sklearn.metrics import adjusted_rand_score

np.random.seed(2025)
random.seed(2025)

def initialize_community1(G, K):

    sizes = np.ones(K, dtype=int)
    remaining = G - K

    extra = np.random.multinomial(remaining, [1/K]*K)
    sizes += extra

    community = np.zeros(G + 1, dtype=int)
    current_idx = 1
    for k in range(1, K + 1):
        n_k = sizes[k - 1]
        community[current_idx:current_idx + n_k] = k
        current_idx += n_k

    return community

parser = argparse.ArgumentParser(description="Command-line arguments.")
parser.add_argument('-G', '--groups', type=int, default=10, help='Number of regions')
parser.add_argument('-K', '--classes', type=int, default=3, help='Number of classes')
parser.add_argument('-test_num', '--test_num', type=int, default=1, help='Test number')
args = parser.parse_args()
G = args.groups
K = args.classes
test_num = args.test_num
print(f"G = {G}, K = {K}, test_num = {test_num}")
group_num = K
community = initialize_community1(G, K)
rho = np.random.rand(G+2) * 0.5

result_dir = f"./dir_distribution_super/{G}_result/{G}_{K}_{test_num}_result"
os.makedirs(result_dir, exist_ok=True)
log_path = os.path.join(result_dir, 'output.log')
class Tee:
    def __init__(self, file, stream):
        self.file = file
        self.stream = stream

    def write(self, data):
        self.file.write(data)
        self.stream.write(data)

    def flush(self):
        self.file.flush()
        self.stream.flush()
log_file = open(log_path, 'w')

sys.stdout = Tee(log_file, sys.stdout)
sys.stderr = Tee(log_file, sys.stderr)

print(community)
print(rho)

data = np.load('./simulation_data/' + str(G) + '_' + str(test_num) + '_simulation_data'+'.npz')
I = data['I']
J = data['J']
X = data['X']
real_rho = data['mat']
real_class = data['community']
S = data['S']
S = int(S)
H = np.dot(X.T, X)
X = np.array(X)

alpha = 0
M = 2500
mu = 0.25
tau = 0.1
lambda_value = 1e-8
record_com = [[] for _ in range(G+2)]
record_rho = [[] for _ in range(G+2)]
print_record_com = [[] for _ in range(G+2)]
accept_rho_num = [0 for _ in range(G+2)]
H = H/S
edge = int(G*(G-1)/2)
waic_likehood_matrix = np.zeros((S, M))
mean = np.zeros(edge)

def restaurant(arr, pass_element):
    _map = dict()
    for i in range(1, len(arr)):
        if i == pass_element:
            continue
        if arr[i] in _map:
            _map[arr[i]] += 1
        else:
            _map[arr[i]] = 1
    lower_bound = 0
    upper_bound = 0
    u = random.random()
    #max_key = 0
    for key, value in _map.items():
        upper_bound += value/(G-1+alpha)
        if u>=lower_bound and u<upper_bound:
            return key
        lower_bound += value/(G-1+alpha)
        #max_key = max(max_key, key)

    for i in range(1,G+1):
        if i not in _map:
            return i


def get_invmatrix(com_arr, rho_arr):
    comm_i = com_arr[I]
    comm_j = com_arr[J]

    is_intra = (comm_i == comm_j)

    edge_comms = comm_i

    mat = np.zeros((edge, edge), dtype=float)

    active_comms = np.unique(edge_comms[is_intra])

    for k in active_comms:
        indices = np.where((edge_comms == k) & is_intra)[0]

        if len(indices) > 0:
            val = math.exp(-rho_arr[k])

            mat[np.ix_(indices, indices)] = val

    mat[np.diag_indices_from(mat)] += lambda_value

    return mat 


def get_likehood(com_arr, rho_arr):
    import scipy.linalg as la

    matrix = get_invmatrix(com_arr, rho_arr)

    try:
        c, low = la.cho_factor(matrix, lower=True)

        logdet = 2 * np.sum(np.log(np.diag(c)))

        Y = la.cho_solve((c, low), X.T)

        trace_val = np.sum(X.T * Y) / S

    except la.LinAlgError:

        eigenvalues = np.linalg.eigvals(matrix)
        logdet = np.sum(np.log(np.abs(eigenvalues) + 1e-100))

        trace_val = np.trace(np.dot(H, np.linalg.pinv(matrix)))

    return -S / 2 * (logdet + trace_val)


record_diff_rho = []

for t in tqdm(range(M)):

    for i in range(1,G+1):
        new_class = restaurant(community, i)
        new_community = community.copy()
        new_community[i] = new_class
        log_likehood_now = get_likehood(new_community, rho)
        log_likehood_pre = get_likehood(community, rho)
        likehood_ratio = log_likehood_now - log_likehood_pre
        if likehood_ratio > 0:
            likehood_ratio = 0
        if min(math.exp(likehood_ratio), 1) > random.random():
            community[i] = new_class
            record_com[i].append(new_class)

    #K = np.concatenate((np.array([0]), np.unique(community))) #the new area
    K = np.unique(community)

    for _index in K:
        new_value = 0

        while True:
            new_value = np.random.normal(loc=rho[_index], scale=tau, size=1)[0]
            if True:#math.fabs(new_value) < 1:  # and new_value > 0:
                break

        new_rho = rho.copy()
        new_rho[_index] = new_value
        log_likehood_now = get_likehood(community, new_rho) + math.log(stats.norm.pdf(new_rho[_index], mu, tau)+1e-8)
        log_likehood_pre = get_likehood(community, rho) + math.log(stats.norm.pdf(rho[_index], mu, tau)+1e-8)
        likehood_ratio = log_likehood_now - log_likehood_pre
        if likehood_ratio > 0:
            likehood_ratio = 0
        if min(math.exp(likehood_ratio), 1) > random.random():
            rho[_index] = new_value
            record_rho[_index].append(new_value)
            accept_rho_num[_index] += 1
        else:
            record_rho[_index].append(rho[_index])

    matrix = get_invmatrix(community, rho)
    record_diff_rho.append(np.sum(np.abs(real_rho-matrix))/(edge*edge))

    dist = multivariate_normal(mean=mean, cov=matrix, allow_singular=True)
    log_probs = dist.logpdf(X)
    log_probs[np.isinf(log_probs) & (log_probs < 0)] = -1e100
    waic_likehood_matrix[:, t] = log_probs

print(waic_likehood_matrix)

#print(community,'\n',rho)
ans_com = np.zeros(G+1, dtype=int)
for i in range(1, G+1):
    counts = np.zeros(G+5, dtype=int)
    max_num = -1
    com_id = 0
    for j in range(len(record_com[i])):
        counts[record_com[i][j]]+=1
        if counts[record_com[i][j]]>max_num:
            max_num = counts[record_com[i][j]]
            com_id = record_com[i][j]
    community[i] = com_id
    ans_com[i] = com_id


K = np.unique(ans_com)
K.sort()
ans_rho = []

for i in K:
    if i == 0:
        continue
    ans = 0
    count = 0
    #print(i,len(record_rho[i]))
    for j in range(len(record_rho[i])):
        if j < 800:
            continue
        count += 1
        ans += record_rho[i][j]
    try:
        ans = ans / count
        ans_rho.append(ans)
    except ZeroDivisionError as e:
        print("class", i, "have 0 element")
        ans_rho.append(-999)

    rho[i] = ans
    print("numbers of class", i, ":", accept_rho_num[i])

print(ans_com,'\n',ans_rho)

for idx in K:
    if idx == 0:
        continue
    data = record_rho[idx]
    bins = np.linspace(min(data), max(data), num=int(max(data) - min(data)) + 2)
    counts, bin_edges = np.histogram(data, bins=bins)
    plt.figure()
    plt.bar(bin_edges[:-1], counts, width=1, edgecolor='black')
    plt.xlabel('Value')
    plt.ylabel('Frequency')
    plt.title(f'Histogram of record_rho[{idx}]')
    plt.savefig(f"{result_dir}/histogram_rho_{idx}.eps", format='eps', transparent=False)
    plt.close()


'get the missclassification------------------------------------------'
miss_class_num = 0
class_and_element = {}
real_class_num_have_element = 0
for i in range(1,G+1):
    class_and_element[i] = []
    for j in range(1,len(real_class)):
        if real_class[j] == i:
            class_and_element[i].append(j)
    if len(class_and_element[i]) != 0:
        class_and_element[i].sort()
        real_class_num_have_element += 1
for i in range(1,G+1):
    if class_and_element[i] != []:
        temp_map = defaultdict(int)
        temp_key = 0
        temp_max_value = 0
        for j in range(len(class_and_element[i])):
            temp_map[community[class_and_element[i][j]]] += 1
        for key, value in temp_map.items():
            if value > temp_max_value:
                temp_max_value = value
                temp_key = key
        miss_class_num += len(class_and_element[i])-temp_max_value
        is_same = 0
        for j in range(1, G+1):
            if class_and_element[j] != [] and i != j:
                for k in range(len(class_and_element[j])):
                    if temp_key == community[class_and_element[j][k]]:
                        is_same = 1
        if is_same == 1:
            miss_class_num += temp_max_value

print('missclassification rate:', miss_class_num/G)
#print(class_and_element)
'--------------------------------------------'
print('L1 of matrix is ', record_diff_rho[-1])



plt.figure(figsize=(10, 6))
for i in K:
    if i == 0:
        continue
    plt.plot(record_rho[i], label=f'rho {i}')

#plt.title('Trace Plot of rho Values Over Iterations for Selected Communities')
plt.xlabel('Iteration')
plt.ylabel('rho Value')
plt.legend(framealpha=1.0)
plt.grid(True, alpha=1.0)
plt.tight_layout()
plt.savefig(f"{result_dir}/trace_rho.eps", format='eps', transparent=False)
plt.close()


plt.figure(figsize=(10, 6))
plt.plot(record_diff_rho, label='Difference in rho')
plt.title('Trace Plot of Difference in rho Values Over Iterations')
plt.xlabel('Iteration')
plt.ylabel('Difference in rho Value')
plt.legend(framealpha=1.0)
plt.grid(True, alpha=1.0)
plt.tight_layout()
plt.savefig(f"{result_dir}/trace_diff_rho.eps", format='eps', transparent=False)
plt.close()

matrix = get_invmatrix(community, rho)
#diff_matrix = np.abs(np.abs(np.dot(real_rho.T, real_rho)) - np.abs(matrix))
diff_matrix = real_rho - matrix

'get sensitivity and specificity---------------------------'
num_TP = 0
num_FN = 0
num_TN = 0
num_FP = 0

for i in range(len(matrix)):
    for j in range(len(matrix[i])):
        if real_rho[i][j] != 0 and matrix[i][j] != 0 and real_rho[i][j] > 1e-7 and matrix[i][j] > 1e-7:
            num_TP += 1
        elif real_rho[i][j] != 0 and real_rho[i][j] > 1e-7 and np.isclose(matrix[i][j], 0, atol=1e-7):
            num_FN += 1
        elif np.isclose(real_rho[i][j], 0, atol=1e-7) and matrix[i][j] != 0 and matrix[i][j] > 1e-7:
            num_FP += 1
        else:
            num_TN += 1

sensitivity = num_TP / (num_TP+num_FN)
specificity = num_TN / (num_TN+num_FP)
print("The sensitivity is ", f"{sensitivity:.2%}")
print("The specificity is ", f"{specificity:.2%}")

'-----------------------Frobenius norm-------------------------'

frobenius_norm = 0
for i in range(len(matrix)):
    for j in range(len(matrix)):
        frobenius_norm += (real_rho[i][j]-matrix[i][j])*(real_rho[i][j]-matrix[i][j])

frobenius_norm = math.sqrt(frobenius_norm) / edge

print("Frobenius norm is ", frobenius_norm)

'-------------------------------------------'

plt.rcParams['figure.dpi'] = 150  
plt.rcParams['figure.autolayout'] = True

all_matrices = [matrix, diff_matrix, real_rho]
max_abs = max(np.max(np.abs(m)) for m in all_matrices)
vmin = -max_abs
vmax = max_abs

heatmap_kws = {
    'cmap': 'coolwarm',
    'annot': False,
    'linewidths': 0,        
    'xticklabels': False,
    'yticklabels': False,
    'cbar': True,           
    'vmin': vmin,
    'vmax': vmax,
    'rasterized': True,      
    'cbar_kws': {'alpha': 1.0}
}

plt.figure(figsize=(10, 8))  
sns.heatmap(matrix, **heatmap_kws)
#plt.title('Matrix Heatmap')
plt.axis('off')  
#plt.subplots_adjust(right=0.85)
plt.savefig(f"{result_dir}/matrix_heatmap.eps", format='eps', bbox_inches='tight',
            pad_inches=0, transparent=False)
plt.close()

plt.figure(figsize=(10, 8))
sns.heatmap(diff_matrix, **heatmap_kws)
#plt.title('Difference Matrix')
plt.axis('off')
#plt.subplots_adjust(right=0.85)
plt.savefig(f"{result_dir}/diff_matrix.eps", format='eps', bbox_inches='tight',
            pad_inches=0, transparent=False)
plt.close()

plt.figure(figsize=(10, 8))
sns.heatmap(real_rho, **heatmap_kws)
#plt.title('Real Rho Matrix')
plt.axis('off')
#plt.subplots_adjust(right=0.85)
plt.savefig(f"{result_dir}/real_rho_matrix.eps", format='eps', bbox_inches='tight',
            pad_inches=0, transparent=False)
plt.close()


#'-----------------------------WAIC_Calculate----------------------------------'

lppd = 0
start_idx = 1249
end_idx = 0
for i in range(S):
    temp_sum = np.longdouble(0)
    max_logp = -np.inf
    iteration = len(waic_likehood_matrix[i])
    start_idx = 1249
    end_idx = iteration
    for j in range(1249, iteration):
        current_value = waic_likehood_matrix[i, j]
        if current_value > max_logp:
            max_logp = current_value

    for j in range(1249, iteration):
        try:
            temp_sum += np.exp(np.longdouble(waic_likehood_matrix[i, j] - max_logp))
        except:
            print(np.longdouble(waic_likehood_matrix[i, j] - max_logp), np.exp(np.longdouble(waic_likehood_matrix[i, j] - max_logp)))

    lppd += np.log(temp_sum) + max_logp + np.log(1 / float(iteration-1249))

variances = np.var(waic_likehood_matrix[:, start_idx:end_idx], axis=1, ddof=1)
pwaic2 = np.sum(variances)

waic = -2*lppd + 2*pwaic2

log_waic = 0
if waic > 0:
    log_waic = np.log(waic)
    print('log waic:', log_waic)
    print('waic:', waic)
else:
    log_waic = np.log(np.abs(waic))
    print('waic:', waic)
    print('log abs waic:', log_waic)

#'-----------------------------------------------------------------------------'


#------------------------------------BIC Calculate--------------------------------

bic = 0
log_bic = 0
iter_round = 0

for i in range(1249, M):
    iter_round += 1
    for j in range(S):
        bic += waic_likehood_matrix[j, i]

bic /= iter_round
bic = -2*bic + (G+len(K)-1)*np.log(S)

if bic > 0:
    log_bic = np.log(bic)
    print('log bic:', log_bic)
    print('bic:', bic)
else:
    log_bic = np.log(np.abs(bic))
    print('log abs bic:', log_bic)
    print('bic:', bic)

#------------------------------------BIC Calculate--------------------------------

#------------------------------------Rhat Calcualte-------------------------------
def calculate_split_rhat(chain, burn_in_fraction=0.38, param_type='continuous'):
    chain = np.array(chain, dtype=np.float64)
    N = len(chain)

    start_idx = int(N * burn_in_fraction)
    samples = chain[start_idx:]
    n_samples = len(samples)

    if n_samples < 2:
        return np.nan

    half = n_samples // 2
    chain1 = samples[:half]
    chain2 = samples[half:2 * half]
    n = half

    var1 = np.var(chain1, ddof=1)
    var2 = np.var(chain2, ddof=1)
    W = 0.5 * (var1 + var2)

    mean1 = np.mean(chain1)
    mean2 = np.mean(chain2)
    grand_mean = 0.5 * (mean1 + mean2)
    B = n * ((mean1 - grand_mean) ** 2 + (mean2 - grand_mean) ** 2)

    var_plus = ((n - 1) / n) * W + (B / n)

    epsilon = 1e-16

    if W < epsilon:

        if param_type == 'discrete':
            return 1.0

        else:
            expected_min_variance = 1e-6
            return np.sqrt((var_plus + expected_min_variance) / epsilon)

    rhat = np.sqrt(var_plus / W)
    return rhat

rhat_communities = []
rhat_rhos = []

print("-" * 30)
print("Calculating Split R-hat...")

for i in range(1, G + 1):
    if len(record_com[i]) > 0:
        val = calculate_split_rhat(record_com[i], param_type='discrete')
        if not np.isnan(val):
            rhat_communities.append(val)

active_classes = np.unique(community)
for k in active_classes:
    if k == 0: continue
    if len(record_rho[k]) > 50:
        val = calculate_split_rhat(record_rho[k], param_type='continuous')

        if not np.isnan(val):
            rhat_rhos.append(val)
            if val > 10:
                print(f"  Warning: Rho class {k} appears stuck (R-hat = {val:.2f})")

rhat_communities = np.array(rhat_communities)
rhat_rhos = np.array(rhat_rhos)
all_rhats = np.concatenate([rhat_communities, rhat_rhos])

print(f"R-hat Diagnostics (Exact Calculation):")

if len(rhat_communities) > 0:
    print(f"Community Parameters:")
    print(f"  Mean: {np.mean(rhat_communities):.4f}")
    print(f"  Std : {np.std(rhat_communities):.10f}")
    print(f"  Max : {np.max(rhat_communities):.4f}")

if len(rhat_rhos) > 0:
    print(f"Rho Parameters:")
    print(f"  Mean: {np.mean(rhat_rhos):.4f}")
    print(f"  Std : {np.std(rhat_rhos):.10f}")
    print(f"  Max : {np.max(rhat_rhos):.4f}")

if len(all_rhats) > 0:
    print(f"Overall Summary:")
    print(f"  Mean: {np.mean(all_rhats):.4f}")
    print(f"  Std : {np.std(all_rhats):.10f}")

#------------------------------------Rhat-End-------------------------------------

#--------------------------------------ARI scores---------------------------------
ari_score = adjusted_rand_score(real_class[1:], community[1:])
print("ARI scores: ", ari_score)
#---------------------------------------------------------------------------------


record_com = np.array(record_com, dtype=object)
record_rho = np.array(record_rho, dtype=object)
record_diff_rho = np.array(record_diff_rho)
accept_rho_num = np.array(accept_rho_num)
waic_likehood_matrix = np.array(waic_likehood_matrix)
community = np.array(community)
rho = np.array(rho)

np.savez(f"{result_dir}/result_data.npz", record_com=record_com, record_rho=record_rho, record_diff_rho=record_diff_rho,
         accept_rho_num=accept_rho_num, waic_likehood_matrix=waic_likehood_matrix, matrix=matrix,
         diff_matrix=diff_matrix, real_rho=real_rho, community=community, rho=rho, bic=bic, log_bic=log_bic)
