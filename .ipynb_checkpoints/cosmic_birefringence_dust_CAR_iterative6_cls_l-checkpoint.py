import numpy as np
from numpy import cos,sin, pi, tan, sqrt
import healpy as hp
import utils_iterative6_sim as utils
import os
from tqdm import tqdm
#colocar las frecuencias a estudiar
freq_list = ['090','143','217','353']#['090','090_2','100','143','150','150_2','217','353']

f_sky_act = 0.9164005073512961#0.5184338073177273
f_sky_planck = 0.9164005073512961#0.5216661304731054
Nbins = 72
delta_bin = 20
l_min = 51
n_iterations = 4
beta_input = 0.3 #esta en grados

with_A = False

split_list = ['A','B']
Nsplits = len(split_list)

beams_full = np.deg2rad(np.array([2.2, 2.2, 9.66, 7.22, 1.4, 1.4, 4.90, 4.92])/60)
alphas_input_full = np.array([0.34, -0.27, 0.91, -0.63, 0.72, 0.11, -0.84, -0.09, 0.18, 0.79, -0.12, -0.88, 0.57, -0.33, -0.71, 0.28])*0
freq_list_full = ['090','090_2', '100', '143', '150', '150_2', '217', '353']
freq_nob_full = ['090A','090B','090_2A','090_2B', '100A','100B', '143A','143B', '150A','150B', '150_2A','150_2B', '217A','217B', '353A','353B']
freq_nob_full = ['090A','090B','090_2A','090_2B', '100A','100B', '143A','143B', '150A','150B', '150_2A','150_2B', '217A','217B', '353A','353B']
ACT_nob = ['090A','090B','090_2A','090_2B', '150A','150B', '150_2A','150_2B']
#beams = np.deg2rad(np.array([2.2, 9.66, 7.22, 1.4, 4.90, 4.92])/60) #From Planck2018 .I.: radians
#beams = np.deg2rad(np.array([9.66, 7.22, 4.90, 4.92])/60)

freq_nob = []
f_array = []
beams = []



for freq in range(len(freq_list_full)):
    if freq_list_full[freq] in freq_list:
        beams.append(beams_full[freq])

for freq in range(len(freq_list)):
    for s in range(Nsplits):
        freq_nob.append(freq_list[freq]+split_list[s])
        if freq_list[freq] in ('090','090_2', '150', '150_2'):
            f_array.append(f_sky_act)
        else:
            f_array.append(f_sky_planck)
print(freq_nob)
index_act = []
for n_index_nob, index_nob in enumerate(freq_nob):
    if index_nob in ACT_nob:
        index_act.append(n_index_nob)
        print('ACT_DETECTED, ',index_nob)
print(index_act)
index_act = set(index_act)

alphas_input = []
for f in freq_nob:
    idx = freq_nob_full.index(f)
    alphas_input.append(alphas_input_full[idx])
alphas_input = np.array(alphas_input)


alphas_input = np.array(alphas_input)


beams = np.array(beams)

l_max = l_min+delta_bin*Nbins
nob = len(freq_list)*Nsplits # this is 100,143,217,353
f_sky = utils.get_f_sky_matrix(nob,np.array(f_array),index_act)

# put all the calculated cross-spectra into a single numpy array
ocs = np.zeros((nob, nob, 4, l_max+1))
ocs_fg = np.zeros((nob, nob, 4, l_max+1))
ocs_o_fg = np.zeros((nob, nob, 4, l_max+1,2))
# load the theory spectra
c_l_th = utils.get_th(freq_list, split_list, l_max, beams, index_act)


c_l_th_comp = np.zeros((l_max+1, nob,nob,2))
c1 = 0
for n_freq1, freq1 in enumerate(freq_list):
	if freq1 == '090':
		freq1_aux = '90'
	elif freq1 == '090_2':
		freq1_aux = '90_2'
	else:
		freq1_aux = freq1
	for n_spli1,split1 in enumerate(split_list):
		c2 = 0    
		for n_freq2, freq2 in enumerate(freq_list):
			if freq2 == '090':
				freq2_aux = '90'
			elif freq2 == '090_2':
				freq2_aux = '90_2'
			else:
				freq2_aux = freq2
			for n_spli2,split2 in enumerate(split_list):
				#if utils.do_not_count_this_eq(n_freq1, n_freq2, n_spli1, n_spli2):
				#	continue # I skip the auto spectra of a map, since I did not even calculate it, there will be 0s in the ocs array
				filename_o = 'cls/Cl_sim_{}{}x{}{}.fits'.format(freq1_aux,split1,freq2_aux,split2)
				filename_fg = 'cls/Cl_sim_{}{}x{}{}_fg_fg.fits'.format(freq1_aux,split1,freq2_aux,split2)
				filename_o_fg = 'cls/Cl_sim_{}{}x{}{}_o_fg.fits'.format(freq1_aux,split1,freq2_aux,split2)
				filename_fg_o = 'cls/Cl_sim_{}{}x{}{}_fg_o.fits'.format(freq1_aux,split1,freq2_aux,split2)

				reverse = False
				if os.path.isfile(filename_o) == False:
					reverse = True
					filename_o = 'cls/Cl_sim_{}{}x{}{}.fits'.format(freq2_aux,split2,freq1_aux,split1)
					filename_fg = 'cls/Cl_sim_{}{}x{}{}_fg_fg.fits'.format(freq2_aux,split2,freq1_aux,split1)
					filename_o_fg = 'cls/Cl_sim_{}{}x{}{}_o_fg.fits'.format(freq2_aux,split2,freq1_aux,split1)
					filename_fg_o = 'cls/Cl_sim_{}{}x{}{}_fg_o.fits'.format(freq2_aux,split2,freq1_aux,split1)
					# we actually load the file with the freqs and splits inverted
				cls_load_o = hp.read_cl(filename_o)
				cls_load_fg = hp.read_cl(filename_fg)
				cls_load_o_fg = hp.read_cl(filename_o_fg)
				cls_load_fg_o = hp.read_cl(filename_fg_o)

				ocs[c1, c2, 0, :] = cls_load_o[0][:l_max+1] #EE
				ocs[c1, c2, 1, :] = cls_load_o[3][:l_max+1] #BB


				ocs_fg[c1, c2, 0, :] = cls_load_fg[0][:l_max+1] #EE
				ocs_fg[c1, c2, 1, :] = cls_load_fg[3][:l_max+1] #BB


                
				if reverse:


					ocs_o_fg[c1, c2, 0, :,0] = cls_load_o_fg[0][:l_max+1] #EE
					ocs_o_fg[c1, c2, 1, :,0] = cls_load_o_fg[3][:l_max+1] #BB
					ocs_o_fg[c1, c2, 0, :,1] = cls_load_fg_o[0][:l_max+1] #EE
					ocs_o_fg[c1, c2, 1, :,1] = cls_load_fg_o[3][:l_max+1] #BB

                
					ocs[c1, c2, 2, :] = cls_load_o[2][:l_max+1] #BE
					ocs[c1, c2, 3, :] = cls_load_o[1][:l_max+1] #BE

					ocs_fg[c1, c2, 2, :] = cls_load_fg[2][:l_max+1] #BE
					ocs_fg[c1, c2, 3, :] = cls_load_fg[1][:l_max+1] #BE



					ocs_o_fg[c1, c2, 2, :,1] = cls_load_fg_o[2][:l_max+1] #EB, o_fg
					ocs_o_fg[c1, c2, 3, :,1] = cls_load_fg_o[1][:l_max+1] #BE. o_fg


					ocs_o_fg[c1, c2, 2, :,0] = cls_load_o_fg[2][:l_max+1] #EB, fg_o
					ocs_o_fg[c1, c2, 3, :,0] = cls_load_o_fg[1][:l_max+1] #BE. fg_o

				else:
					ocs_o_fg[c1, c2, 0, :,1] = cls_load_o_fg[0][:l_max+1] #EE
					ocs_o_fg[c1, c2, 1, :,1] = cls_load_o_fg[3][:l_max+1] #BB
					ocs_o_fg[c1, c2, 0, :,0] = cls_load_fg_o[0][:l_max+1] #EE
					ocs_o_fg[c1, c2, 1, :,0] = cls_load_fg_o[3][:l_max+1] #BB

        
					ocs[c1, c2, 2, :] = cls_load_o[1][:l_max+1] #EB
					ocs[c1, c2, 3, :] = cls_load_o[2][:l_max+1] #EB
					ocs_fg[c1, c2, 2, :] = cls_load_fg[1][:l_max+1] #EB
					ocs_fg[c1, c2, 3, :] = cls_load_fg[2][:l_max+1] #EB

					ocs_o_fg[c1, c2, 2, :,1] = cls_load_o_fg[1][:l_max+1] #EB o_fg =  BE fg_o
					ocs_o_fg[c1, c2, 3, :,1] = cls_load_o_fg[2][:l_max+1] #BE o_fg =  EB fg_o


					ocs_o_fg[c1, c2, 2, :,0] = cls_load_fg_o[1][:l_max+1] #EB fg_o = BE o_fg
					ocs_o_fg[c1, c2, 3, :,0] = cls_load_fg_o[2][:l_max+1] #BE fg_o = EB fg_o


				c_l_th_comp[:,c1,c2,0] = c_l_th[:l_max+1,n_freq1,n_freq2,n_spli1,n_spli2,0]
				c_l_th_comp[:,c1,c2,1] = c_l_th[:l_max+1,n_freq1,n_freq2,n_spli1,n_spli2,1]
				c2 += 1
		c1 += 1

ocs_bin, ocs_fg_bin, ocs_o_fg_bin, c_l_th_bin = utils.bin_cls(
    ocs,
    ocs_fg,
    ocs_o_fg,
    c_l_th_comp,
    l_min=l_min,
    delta_bin=delta_bin,
    Nbins=Nbins)


N = nob + 2
alphas = np.zeros(nob)
beta = 0
results = np.zeros((N, N))
iterative_history = np.zeros((N, N, n_iterations))

if with_A:
    Amplitude = 1
else:
    Amplitude = 0
    Amplitude_start = Amplitude

for iteration in tqdm(range(n_iterations), desc="Iterando", ncols=100):
    COV = utils.cov(freq_list, split_list, l_max, nob, ocs, ocs_fg, ocs_o_fg, alphas, beta, Amplitude, f_sky, l_min, beams, index_act)
    bin_COV = utils.bin_obs_cov(COV, l_min, l_max, delta_bin, Nbins)
    COV_1 = utils.invC_ab(nob, bin_COV, Nbins, delta_bin, l_min, index_act)
    if with_A:
        A, b = utils.A_matrix(COV_1, nob+2, ocs_bin, ocs_fg_bin, c_l_th_bin, nob), utils.get_b_m(COV_1, nob+2, ocs_bin, ocs_fg_bin, c_l_th_bin, nob)
    else:
        A, b = utils.A_matrix_no_A(COV_1, nob+2, ocs_bin, ocs_fg_bin, c_l_th_bin, nob), utils.get_b_m_no_A(COV_1, nob+2, ocs_bin, c_l_th_bin, nob)
    parameters = np.linalg.solve(A, b)
    #print("cond(A) =", np.linalg.cond(A))
    Cov_it = np.linalg.inv(A)
    var_it = np.diag(Cov_it)
    sigma_it = np.sqrt(var_it)
    if with_A:
        alphas[:] = parameters[2:]
        beta = parameters[1]
        Amplitude = parameters[0]
        # covarianza de esta iteración
    # conversiones
        beta_deg_it = np.degrees(beta)
        alphas_deg_it = np.degrees(alphas)
        sigma_beta_deg_it = np.degrees(sigma_it[1])
        sigma_alphas_deg_it = np.degrees(sigma_it[2:])

    # --- Amplitude ---
        iterative_history[0, 0, iteration] = Amplitude
        iterative_history[0, 1, iteration] = sigma_it[0]
        iterative_history[0, 2, iteration] = (Amplitude - 1)/sigma_it[0] if sigma_it[0]!=0 else np.nan

    else:
        alphas[:] = parameters[1:]
        beta = parameters[0]
    # conversiones
        beta_deg_it = np.degrees(beta)
        alphas_deg_it = np.degrees(alphas)
        sigma_beta_deg_it = np.degrees(sigma_it[0])
        sigma_alphas_deg_it = np.degrees(sigma_it[1:])

    # --- Beta ---
    iterative_history[1, 0, iteration] = beta_deg_it
    iterative_history[1, 1, iteration] = sigma_beta_deg_it
    iterative_history[1, 2, iteration] = (beta_deg_it - beta_input)/sigma_beta_deg_it if sigma_beta_deg_it!=0 else np.nan
    for i in range(nob):
        p = i + 2
        iterative_history[p, 0, iteration] = alphas_deg_it[i]
        iterative_history[p, 1, iteration] = sigma_alphas_deg_it[i]
        iterative_history[p, 2, iteration] = (
            (alphas_deg_it[i] - alphas_input[i]) / sigma_alphas_deg_it[i]
            if sigma_alphas_deg_it[i]!=0 else np.nan
        )
#print('A new iteration '+str(iteration+1)+' = ',parameters[0],'angulos new iteration '+str(iteration+1)+' = ',180/np.pi*(parameters[1:]))
# Resultados
if with_A:
    sigma_beta_deg = np.degrees(sigma_it[1])      # Error del ángulo de birrefringencia (beta)
    sigma_alphas_deg = np.degrees(sigma_it[2:])   # Error de los ángulos de calibración (alphas)
else:
    sigma_beta_deg = np.degrees(sigma_it[0])      # Error del ángulo de birrefringencia (beta)
    sigma_alphas_deg = np.degrees(sigma_it[1:]) 

beta_deg = np.degrees(beta)
alphas_deg = np.degrees(alphas)
if with_A:
    print(
    f"A obtanined: {Amplitude:.3f} ± {sigma_it[0]:.3f}")
print(
    f"Beta obtained: {beta_deg:.3f} ± {sigma_beta_deg:.3f} degrees, "
    f"with an input of {beta_input}, and a diference of {((beta_deg-beta_input)/sigma_beta_deg):.3f} sigma"
)
print('Detection of '+str(beta_deg/sigma_beta_deg)+' sigma')

for i in range(nob):
    print(
        f"Alpha {freq_nob[i]} obtained: {alphas_deg[i]:.3f} ± {sigma_alphas_deg[i]:.3f} degrees, "
        f"with an input of {alphas_input[i]} and a diference of {((alphas_deg[i] - alphas_input[i]) / sigma_alphas_deg[i]):.3f} sigma"
    )



# =========================================================
# Estructura:
# param index:
# 0  -> Amplitude
# 1  -> beta
# 2: -> alphas
#
# j index:
# 0 -> valor
# 1 -> sigma
# 2 -> distancia en sigma
# =========================================================
if with_A:
    # ---------- Amplitude ----------
    results[0, 0] = Amplitude
    results[0, 1] = sigma_it[0]
    results[0, 2] = (Amplitude - 1)/sigma_it[0]   # no hay input físico para amplitude
    
    # ---------- Beta ----------
    results[1, 0] = beta_deg
    results[1, 1] = sigma_beta_deg
    results[1, 2] = (beta_deg - beta_input) / sigma_beta_deg
    
    # ---------- Alphas ----------
    for i in range(nob):
        p = i + 2  # índice del parámetro en results
    
        results[p, 0] = alphas_deg[i]
        results[p, 1] = sigma_alphas_deg[i]
        results[p, 2] = (alphas_deg[i] - alphas_input[i]) / sigma_alphas_deg[i]

# -------------------------
# Guardar
# -------------------------
    np.save('output/Iterative_history_V6_Data_with_A_range_'+str(l_min)+'_'+str(l_max)+'_with_beams.npy', iterative_history)
    np.save('output/Iterative_results_V6_Data_with_A_range_'+str(l_min)+'_'+str(l_max)+'_with_beams.npy', results)
else:    
    # ---------- Beta ----------
    results[1, 0] = beta_deg
    results[1, 1] = sigma_beta_deg
    results[1, 2] = (beta_deg - beta_input) / sigma_beta_deg
    
    # ---------- Alphas ----------
    for i in range(nob):
        p = i + 2  # índice del parámetro en results
    
        results[p, 0] = alphas_deg[i]
        results[p, 1] = sigma_alphas_deg[i]
        results[p, 2] = (alphas_deg[i] - alphas_input[i]) / sigma_alphas_deg[i]

# -------------------------
# Guardar
# -------------------------
    np.save('output/Iterative_history_V6_Data_no_A_start_'+str(Amplitude_start)+'_range_'+str(l_min)+'_'+str(l_max)+'_with_beams.npy', iterative_history)
    np.save('output/Iterative_results_V6_Data_no_A_start_'+str(Amplitude_start)+'_range_'+str(l_min)+'_'+str(l_max)+'_with_beams.npy', results)
