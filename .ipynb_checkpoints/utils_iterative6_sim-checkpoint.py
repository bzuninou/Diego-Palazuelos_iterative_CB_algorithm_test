import numpy as np
from numpy import cos, sin, tan
import healpy as hp
import camb
def get_th(freq_list, split_list, l_max, beams, index_act):
    Nfreqs=len(freq_list)
    Nsplits=len(split_list)
    # window function
    pixwin_1024 = hp.sphtfunc.pixwin(2048, pol=True, lmax=l_max+1)
    #Wl_name = '/ZeusRAID/users/chervias/CMBwork/Planck_data/npipe/beams_and_windows/Wl_npipe6v20_{}{}x{}{}.fits'
    
    # cosmology
    # LCDM spectra. Cosmological parameters from Planck 2018
    cp = camb.set_params(tau=0.0544, ns=0.9649, H0=67.36, ombh2=0.02237, omch2=0.12, As=2.1e-09, lmax=l_max)
    camb_results = camb.get_results(cp)
    all_cls_th = camb_results.get_cmb_power_spectra(lmax=l_max, raw_cl=True)['total']
    cl_th = np.zeros((l_max+1, Nfreqs, Nfreqs, Nsplits, Nsplits, 2))
    #beam_test = hp.gauss_beam(np.deg2rad(4.2375/60), lmax=l_max, pol=True)
    #print('array_beams_gettheo', beams*180/np.pi*60)    
    for n_freq1 in range(Nfreqs):
        freq1 = freq_list[n_freq1]
        b1 = hp.gauss_beam(beams[n_freq1], lmax=l_max, pol=True)
        p1 = np.ones_like(pixwin_1024[1])
        for n_split1 in range(Nsplits):
            split1 = split_list[n_split1]
            if n_freq1*2+n_split1 not in index_act:
                p1 = pixwin_1024[1]
            for n_freq2 in range(Nfreqs):
                freq2 = freq_list[n_freq2]
                b2 = hp.gauss_beam(beams[n_freq2], lmax=l_max, pol=True)
                p2 = np.ones_like(pixwin_1024[1])
                for n_split2 in range(Nsplits):
                    split2 = split_list[n_split2]  
                    if n_freq2*2+n_split2 not in index_act:
                        p2 = pixwin_1024[1]
                    for l in range(l_max+1):
                        # 0 is EE, 1 is BB in the last index
                        cl_th[l,n_freq1,n_freq2,n_split1,n_split2,0] = all_cls_th[l,1] * 2.7255**2 * b1[l,1] * b2[l,1]# * p1[l]* p2[l]
                        cl_th[l,n_freq1,n_freq2,n_split1,n_split2,1] = all_cls_th[l,2] * 2.7255**2 * b1[l,2] * b2[l,2]# * p1[l]* p2[l]
    return cl_th
def bin_cls(
    ocs,
    ocs_fg,
    ocs_o_fg,
    c_l_th,
    l_min=51,
    delta_bin=20,
    Nbins=72):
    """
    Bins observed spectra and theory EE/BB spectra.

    Parameters
    ----------
    ocs : (nob, nob, 4, lmax+1)
    ocs_fg : (nob, nob, 4, lmax+1)
    ocs_o_fg : (nob, nob, 4, lmax+1, 2)
    c_l_th : (lmax+1, nob, nob, 2)
    Returns
    -------
    ocs_bin : (nob, nob, 4, Nbins)
    ocs_fg_bin : (nob, nob, 4, Nbins)
    ocs_o_fg_bin : (nob, nob, 4, 2, Nbins)
    c_l_th_bin : (Nbins, nob, nob, 2)
    """
    dl = delta_bin
    nob = ocs.shape[0]

    ocs_bin = np.zeros((nob, nob, 4,Nbins))
    ocs_fg_bin = np.zeros((nob, nob, 4,Nbins))
    ocs_o_fg_bin = np.zeros((nob, nob, 4, Nbins, 2))
    c_l_th_bin = np.zeros((Nbins, nob, nob, 2))

    for b in range(Nbins):
        o = np.zeros((nob, nob, 4))
        fg = np.zeros((nob, nob, 4))
        o_fg = np.zeros((nob, nob, 4, 2))
        th = np.zeros((nob, nob, 2))

        l0 = l_min + b * delta_bin
        l1 = l0 + delta_bin
        for l in range(l0,l1):
            o[:,:,:] += ocs[:,:,:,l]
            fg[:,:,:] += ocs_fg[:,:,:,l]
            o_fg[:,:,:,:] += ocs_o_fg[:,:,:,l,:]
            th[:,:,:] += c_l_th[l,:,:,:]

        ocs_bin[:,:,:,b] = o[:,:,:]/dl
        ocs_fg_bin[:,:,:,b] = fg[:,:,:]/dl
        ocs_o_fg_bin[:,:,:,b,:] = o_fg[:,:,:,:]/dl
        c_l_th_bin[b,:,:,:] = th[:,:,:]/dl

    return ocs_bin, ocs_fg_bin, ocs_o_fg_bin, c_l_th_bin

def bin_obs_cov(obs_cov, l_min, l_max, dl, N):
    nob = obs_cov.shape[0]
    cov_bin = np.zeros((nob,nob,nob,nob,N))
    for bin_l in range(N):
        s = np.zeros((nob,nob,nob,nob))
        l0 = l_min + bin_l* dl
        lf = l0 + dl
        for l in range(l0,lf):
            s += obs_cov[:,:,:,:,l]
        cov_bin[:,:,:,:,bin_l] = s/dl**2
        
    return cov_bin


def Cov_o_o(l_max, nob, ocs, alphas): # alphas, ocs y nobs en formato [1A,1B,2A,2B...]    0,1,2,3 en ocs es EE,BB,EB,BE respectivamente
    obs_cov = np.zeros((nob,nob,nob,nob, l_max+1))
    for i in range(nob):
        ai = alphas[i]
        for j in range(nob):
            aj = alphas[j]
            for p in range(nob):
                ap = alphas[p]
                for q in range(nob):
                    aq = alphas[q]
                    t1 = ocs[i,p,0,:]*ocs[j,q,1,:]
                    t2 = ocs[i,q,2,:]*ocs[j,p,3,:]
                    t3 = sin(4*ap)/(cos(4*ap)+cos(4*aq))*(ocs[i,p,2,:]*ocs[j,q,1,:]+ocs[i,q,2,:]*ocs[j,p,1,:])
                    t4 = sin(4*aq)/(cos(4*ap)+cos(4*aq))*(ocs[i,p,0,:]*ocs[j,q,3,:]+ocs[i,q,0,:]*ocs[j,p,3,:])
                    t5 = sin(4*ai)/(cos(4*ai)+cos(4*aj))*(ocs[i,p,3,:]*ocs[j,q,1,:]+ocs[i,q,1,:]*ocs[j,p,3,:])
                    t6 = sin(4*aj)/(cos(4*ai)+cos(4*aj))*(ocs[i,p,0,:]*ocs[j,q,2,:]+ocs[i,q,2,:]*ocs[j,p,0,:])
                    t7 = sin(4*aj)*sin(4*aq)/((cos(4*ap)+cos(4*aq))*(cos(4*ai)+cos(4*aj)))*(ocs[i,p,0,:]*ocs[j,q,0,:]+ocs[i,q,0,:]*ocs[j,p,0,:])
                    t8 = sin(4*ai)*sin(4*ap)/((cos(4*ap)+cos(4*aq))*(cos(4*ai)+cos(4*aj)))*(ocs[i,p,1,:]*ocs[j,q,1,:]+ocs[i,q,1,:]*ocs[j,p,1,:])
                    t9 = sin(4*aj)*sin(4*ap)/((cos(4*ap)+cos(4*aq))*(cos(4*ai)+cos(4*aj)))*(ocs[i,p,2,:]*ocs[j,q,2,:]+ocs[i,q,2,:]*ocs[j,p,2,:])
                    t10 = sin(4*ai)*sin(4*aq)/((cos(4*ap)+cos(4*aq))*(cos(4*ai)+cos(4*aj)))*(ocs[i,p,3,:]*ocs[j,q,3,:]+ocs[i,q,3,:]*ocs[j,p,3,:])
                    obs_cov[i,j,p,q,:] = t1+t2+t3-t4+t5-t6+t7+t8-t9-t10
    return obs_cov
#correr cov matriz para el mismo mapa (guardados en los ocs) o power spectrums de 1s y zeros
# Probar C para el calculo de la matriz
def bin_obs_cov(obs_cov, l_min, l_max, dl, N):
    nob = obs_cov.shape[0]
    cov_bin = np.zeros((nob,nob,nob,nob,N))
    for bin_l in range(N):
        s = np.zeros((nob,nob,nob,nob))
        l0 = l_min + bin_l* dl
        lf = l0 + dl
        for l in range(l0,lf):
            s += obs_cov[:,:,:,:,l]
        cov_bin[:,:,:,:,bin_l] = s/dl**2
        
    return cov_bin


def Cov_o_o(l_max, nob, ocs, alphas): # alphas, ocs y nobs en formato [1A,1B,2A,2B...]    0,1,2,3 en ocs es EE,BB,EB,BE respectivamente
    obs_cov = np.zeros((nob,nob,nob,nob, l_max+1))
    for i in range(nob):
        ai = alphas[i]
        for j in range(nob):
            aj = alphas[j]
            for p in range(nob):
                ap = alphas[p]
                for q in range(nob):
                    aq = alphas[q]
                    t1 = ocs[i,p,0,:]*ocs[j,q,1,:]
                    t2 = ocs[i,q,2,:]*ocs[j,p,3,:]
                    t3 = sin(4*ap)/(cos(4*ap)+cos(4*aq))*(ocs[i,p,2,:]*ocs[j,q,1,:]+ocs[i,q,2,:]*ocs[j,p,1,:])
                    t4 = sin(4*aq)/(cos(4*ap)+cos(4*aq))*(ocs[i,p,0,:]*ocs[j,q,3,:]+ocs[i,q,0,:]*ocs[j,p,3,:])
                    t5 = sin(4*ai)/(cos(4*ai)+cos(4*aj))*(ocs[i,p,3,:]*ocs[j,q,1,:]+ocs[i,q,1,:]*ocs[j,p,3,:])
                    t6 = sin(4*aj)/(cos(4*ai)+cos(4*aj))*(ocs[i,p,0,:]*ocs[j,q,2,:]+ocs[i,q,2,:]*ocs[j,p,0,:])
                    t7 = sin(4*aj)*sin(4*aq)/((cos(4*ap)+cos(4*aq))*(cos(4*ai)+cos(4*aj)))*(ocs[i,p,0,:]*ocs[j,q,0,:]+ocs[i,q,0,:]*ocs[j,p,0,:])
                    t8 = sin(4*ai)*sin(4*ap)/((cos(4*ap)+cos(4*aq))*(cos(4*ai)+cos(4*aj)))*(ocs[i,p,1,:]*ocs[j,q,1,:]+ocs[i,q,1,:]*ocs[j,p,1,:])
                    t9 = sin(4*aj)*sin(4*ap)/((cos(4*ap)+cos(4*aq))*(cos(4*ai)+cos(4*aj)))*(ocs[i,p,2,:]*ocs[j,q,2,:]+ocs[i,q,2,:]*ocs[j,p,2,:])
                    t10 = sin(4*ai)*sin(4*aq)/((cos(4*ap)+cos(4*aq))*(cos(4*ai)+cos(4*aj)))*(ocs[i,p,3,:]*ocs[j,q,3,:]+ocs[i,q,3,:]*ocs[j,p,3,:])
                    obs_cov[i,j,p,q,:] = t1+t2+t3-t4+t5-t6+t7+t8-t9-t10
    return obs_cov
#correr cov matriz para el mismo mapa (guardados en los ocs) o power spectrums de 1s y zeros
# Probar C para el calculo de la matriz
def Cov_fg_fg(l_max, nob, ocs_fg, alphas, A): # alphas, ocs y nobs en formato [1A,1B,2A,2B...]    0,1,2,3 en ocs es EE,BB,EB,BE respectivamente
    obs_cov = np.zeros((nob,nob,nob,nob, l_max+1))
    if A == 0:
        return obs_cov
    else:
        for i in range(nob):
            ai = alphas[i]
            for j in range(nob):
                aj = alphas[j]
                for p in range(nob):
                    ap = alphas[p]
                    for q in range(nob):
                        aq = alphas[q]
                        
                        mul = 4 * A**2 /((cos(4*ai)+cos(4*aj))*(cos(4*ap)+cos(4*aq)))
                        
                        t1 =  cos(2*ai)* cos(2*aj)* cos(2*ap)* cos(2*aq)* (ocs_fg[i,p,0,:]*ocs_fg[j,q,1,:]+ocs_fg[i,q,2,:]*ocs_fg[j,p,3,:])
                        
                        t2 = cos(2*ai)* cos(2*aj)* sin(2*ap)* sin(2*aq) * (ocs_fg[i,p,2,:]*ocs_fg[j,q,3,:]+ocs_fg[i,q,0,:]*ocs_fg[j,p,1,:])
                        
                        t3 = sin(2*ai)* sin(2*aj)* cos(2*ap)* cos(2*aq) * (ocs_fg[i,p,3,:]*ocs_fg[j,q,2,:]+ocs_fg[i,q,1,:]*ocs_fg[j,p,0,:])
                        
                        t4 = sin(2*ai)* sin(2*aj)* sin(2*ap)* sin(2*aq) * (ocs_fg[i,p,1,:]*ocs_fg[j,q,0,:]+ocs_fg[i,q,3,:]*ocs_fg[j,p,2,:])
                        
                        obs_cov[i,j,p,q,:] = mul*(t1 + t2 + t3 + t4)
        return obs_cov

def Cov_CMB_p_CMBo(freq_list, split_list, l_max, beams, alphas, beta, index_act):
    beams_adapted = np.repeat(beams, 2)
    #print('array_beams_utils', beams_adapted*180/np.pi*60)
    pixwin_1024 = hp.sphtfunc.pixwin(2048, pol=True, lmax=l_max)[1]
    cp = camb.set_params(tau=0.0544, ns=0.9649, H0=67.36, ombh2=0.02237, omch2=0.12, As=2.1e-09, lmax=l_max)
    camb_results = camb.get_results(cp)
    all_cls_th = camb_results.get_cmb_power_spectra(lmax=l_max, raw_cl=True)['total']*(2.7255**2)
    chi = (all_cls_th[:,1]**2 + all_cls_th[:,2]**2)
    nob = len(freq_list)*len(split_list)
    obs_cov = np.zeros((nob,nob,nob,nob, l_max+1))
    sin24b = sin(4*beta)**2
    #beam_test = hp.gauss_beam(np.deg2rad(4.2375/60), lmax=l_max, pol=True)[:,1]
    for i in range(nob):
        w_i = np.ones_like(pixwin_1024)
        ai = alphas[i]
        bi = hp.gauss_beam(beams_adapted[i], lmax=l_max, pol=True)[:,1]
        if (i not in index_act):
            w_i = pixwin_1024
        for j in range(nob):
            aj = alphas[j]
            bj = hp.gauss_beam(beams_adapted[j], lmax=l_max, pol=True)[:,1]
            w_j = np.ones_like(pixwin_1024)
            if (j not in index_act):
                w_j = pixwin_1024
            for p in range(nob):
                ap = alphas[p]
                bp = hp.gauss_beam(beams_adapted[p], lmax=l_max, pol=True)[:,1]
                w_p = np.ones_like(pixwin_1024)
                if (p not in index_act):
                    w_p = pixwin_1024
                for q in range(nob):
                    aq = alphas[q]
                    bq = hp.gauss_beam(beams_adapted[q], lmax=l_max, pol=True)[:,1]
                    w_q = np.ones_like(pixwin_1024)
                    if (q not in index_act):
                        w_q = pixwin_1024
                    obs_cov[i,j,p,q,:] =  sin24b*(-1)*chi/(2*cos(2*ai+2*aj)*cos(2*ap+2*aq)) * (bi*bj*bp*bq)# * (w_i*w_j*w_p*w_q)
                    
    return obs_cov

def Cov_fg_o(l_max, nob, ocs_o_fg, alphas, A): # alphas, ocs y nobs en formato [1A,1B,2A,2B...]    0,1,2,3 en ocs es EE,BB,EB,BE respectivamente, ultimo indice indica si es fg_o o o_fg (0 y 1 resp)
    obs_cov = np.zeros((nob,nob,nob,nob, l_max+1))
    if A == 0:
        return obs_cov
    else:
        for i in range(nob):
            ai = alphas[i]
            for j in range(nob):
                aj = alphas[j]
                for p in range(nob):
                    ap = alphas[p]
                    for q in range(nob):
                        aq = alphas[q]
                    
                        t1 = 2 * A * cos(2*ai)* cos(2*aj)/(cos(4*ai) + cos(4*aj)) * (ocs_o_fg[i,p,0,:,0]*ocs_o_fg[j,q,1,:,0]+ocs_o_fg[i,q,2,:,0]*ocs_o_fg[j,p,3,:,0])
                    
                        t2 = 2 * A * cos(2*ap)* cos(2*aq)/(cos(4*ap) + cos(4*aq)) * (ocs_o_fg[i,p,0,:,1]*ocs_o_fg[j,q,1,:,1]+ocs_o_fg[i,q,2,:,1]*ocs_o_fg[j,p,3,:,1])
                    
                        t3 = 2 * A * sin(2*ai)* sin(2*aj)/(cos(4*ai) + cos(4*aj)) * (ocs_o_fg[i,p,3,:,0]*ocs_o_fg[j,q,2,:,0]+ocs_o_fg[i,q,1,:,0]*ocs_o_fg[j,p,0,:,0])  
                        
                        t4 = 2 * A * sin(2*ap)* sin(2*aq)/(cos(4*ap) + cos(4*aq)) * (ocs_o_fg[i,p,2,:,1]*ocs_o_fg[j,q,3,:,1]+ocs_o_fg[i,q,0,:,1]*ocs_o_fg[j,p,1,:,1])  
                        
                        t5 = 2 * A * cos(2*ap)* cos(2*aq) * sin(4*aj)/(cos(4*ai) + cos(4*aj)+cos(4*ap) + cos(4*aq)) * (ocs_o_fg[i,p,0,:,1]*ocs_o_fg[j,q,2,:,1]+ocs_o_fg[i,q,2,:,1]*ocs_o_fg[j,p,0,:,1])  

                        t6 = 2 * A * cos(2*ai)* cos(2*aj) * sin(4*aq)/(cos(4*ai) + cos(4*aj)+cos(4*ap) + cos(4*aq)) * (ocs_o_fg[i,p,0,:,0]*ocs_o_fg[j,q,2,:,0]+ocs_o_fg[i,q,0,:,0]*ocs_o_fg[j,p,3,:,0])  

                        t7 = 2 * A * sin(2*ap)* sin(2*aq) * sin(4*aj)/(cos(4*ai) + cos(4*aj)+cos(4*ap) + cos(4*aq)) * (ocs_o_fg[i,p,2,:,1]*ocs_o_fg[j,q,0,:,1]+ocs_o_fg[i,q,0,:,1]*ocs_o_fg[j,p,2,:,1])  

                        t8 = 2 * A * sin(2*ai)* sin(2*aj) * sin(4*aq)/(cos(4*ai) + cos(4*aj)+cos(4*ap) + cos(4*aq)) * (ocs_o_fg[i,p,3,:,0]*ocs_o_fg[j,q,0,:,0]+ocs_o_fg[i,q,3,:,0]*ocs_o_fg[j,p,0,:,0])  

                        t9 = 2 * A * cos(2*ap)* cos(2*aq) * sin(4*ai)/(cos(4*ai) + cos(4*aj)+cos(4*ap) + cos(4*aq)) * (ocs_o_fg[i,p,3,:,1]*ocs_o_fg[j,q,1,:,1]+ocs_o_fg[i,q,1,:,1]*ocs_o_fg[j,p,3,:,1]) 

                        t10 = 2 * A * cos(2*ai)* cos(2*aj) * sin(4*ap)/(cos(4*ai) + cos(4*aj)+cos(4*ap) + cos(4*aq)) * (ocs_o_fg[i,p,2,:,0]*ocs_o_fg[j,q,1,:,0]+ocs_o_fg[i,q,2,:,0]*ocs_o_fg[j,p,1,:,0]) 

                        t11 = 2 * A * sin(2*ap)* sin(2*aq) * sin(4*ai)/(cos(4*ai) + cos(4*aj)+cos(4*ap) + cos(4*aq)) * (ocs_o_fg[i,p,1,:,1]*ocs_o_fg[j,q,3,:,1]+ocs_o_fg[i,q,3,:,1]*ocs_o_fg[j,p,1,:,1]) 

                        t12 = 2 * A * sin(2*ai)* sin(2*aj) * sin(4*ap)/(cos(4*ai) + cos(4*aj)+cos(4*ap) + cos(4*aq)) * (ocs_o_fg[i,p,1,:,0]*ocs_o_fg[j,q,2,:,0]+ocs_o_fg[i,q,1,:,0]*ocs_o_fg[j,p,2,:,0]) 
                        
                        obs_cov[i,j,p,q,:] = t5 + t6 + t7 + t8 - (t1 + t2 + t3 + t4 + t9 + t10 + t11 + t12)
        return obs_cov


def cov(freq_list, split_list, l_max, nob, ocs, ocs_fg, ocs_o_fg, alphas, beta, A, f_sky, l_min, beams, index_act):
    C = Cov_o_o(l_max, nob, ocs, alphas)
    C += Cov_fg_fg(l_max, nob, ocs_fg, alphas, A)
    C += Cov_fg_o(l_max, nob, ocs_o_fg, alphas, A)
    C += Cov_CMB_p_CMBo(freq_list, split_list, l_max, beams, alphas, beta, index_act)
    for l in range(l_max):
        if l < l_min:
            C[:,:,:,:,l] = 0
        else:
            C[:,:,:,:,l] /= (2*l+1)
        C[:,:,:,:,l] /= f_sky
    return C


def invC_ab(nob, C_ijpq, N, dl, lmin, index_act):
    n = nob**2
    C_1_abl = np.zeros((N, n, n))
    for l in range(N):
        C_ab = np.zeros((n, n))
        for i in range(nob):
            for j in range(nob):
                a = i*nob+j
                for p in range(nob):
                    for q in range(nob):
                        b = p*nob+q
                        C_ab[a,b] = C_ijpq[i,j,p,q,l]

        C_ab_filtered = get_C_ab_filtered_dynamic(C_ab, l, nob, dl, lmin, index_act)
        
        # 2. Invertimos solo si la matriz no es vacía o singular
        try:
            C_1_abL_filtered = np.linalg.inv(C_ab_filtered)
            # 3. Reconstruimos a la forma (n, n) respetando la máscara de l
            C_1_abl[l, :, :] = rebuild_dynamic(C_1_abL_filtered, l, nob, dl, lmin, index_act)
        except np.linalg.LinAlgError:
            # En caso de que el filtro sea tan agresivo que no sea invertible
            C_1_abl[l, :, :] = 0 
            print('error, A no inverttible')

    return C_1_abl
    #    C_ab_filtered = get_C_ab_filtered(C_ab)
    #    C_1_abL_filtered = np.linalg.inv(C_ab_filtered)
    #    C_1_abl[l,:,:] = rebuild(C_1_abL_filtered,nob)
    #return C_1_abl

def get_C_ab_filtered_dynamic(C_ab, l, nob, dl, lmin, index_act):
    mask = get_mask_for_l(l, nob, dl, lmin, index_act)
    return C_ab[mask][:, mask]

def rebuild_dynamic(C_filtered, l, nob, dl, lmin, index_act):
    n_full = nob**2
    C_rebuilt = np.zeros((n_full, n_full))
    mask = get_mask_for_l(l, nob, dl, lmin, index_act)
    valid_indices = np.arange(n_full)[mask]
    
    C_rebuilt[np.ix_(valid_indices, valid_indices)] = C_filtered
    return C_rebuilt

    
def get_mask_for_l(l, nob, dl, lmin, index_act):
    n_full = nob**2
    indices = np.arange(n_full)
    i_idx = indices // nob
    j_idx = indices % nob
    
    # Condición base siempre presente: i != j
    mask = (i_idx != j_idx)
    
    #if (lmin+dl*l < 511):
    #    for idx in range(n_full):
    #        if (i_idx[idx] in index_act) or (j_idx[idx] in index_act):
    #            mask[idx] = False
    #elif (lmin+dl*l > 1491):
    #    for idx in range(n_full):
    #        if (i_idx[idx] not in index_act) or (j_idx[idx] not in index_act):
    #            mask[idx] = False         
    return mask



def get_b1(COV_1, ocs, cl_th,nob):
    l_b_max = COV_1.shape[0]
    value = 0
    for l in range(l_b_max):
        for i in range(nob):
            for j in range(nob):
                if i == j:
                    continue
                a = i * nob + j
                for p in range(nob):
                    for q in range(nob):
                        if p == q:
                            continue
                        b = p * nob + q
                        value += ocs[i,j,2,l]*COV_1[l,a,b]*(cl_th[l,p,q,0]-cl_th[l,p,q,1])
    value *= 2
    return value

def get_b_alpham(COV_1, ocs, nob,m):
    l_b_max = COV_1.shape[0]
    value = 0
    for l in range(l_b_max):
        for i in range(nob):
            if i == m:
                continue
            a1 = i * nob + m
            a2 = m * nob + i
            for p in range(nob):
                for q in range(nob):
                    if p == q:
                        continue
                    b = p * nob + q
                    value += (ocs[i,m,0,l] * COV_1[l,a1,b] * ocs[p,q,2,l] - ocs[m,i,1,l] * COV_1[l,a2,b] * ocs[p,q,2,l])
    value *= 2
    return value

def A_matrix(COV_1, num_param, ocs, ocs_fg, cl_th, nob):
    A_mn = np.zeros((num_param,num_param))
    used_index = []
    for m in range(num_param):
        for n in range(num_param):
            if m == n:
                if m == 0:
                    A_mn[0,0] = getA_00(COV_1, ocs_fg,nob)
                elif m == 1:
                    A_mn[1,1] = getA_11(COV_1, cl_th, ocs, nob)
                else:
                    amn = getA_mn(COV_1, ocs, nob,m-2,m-2)
                    A_mn[m,m] = amn
                    used_index.append((m,m))
            elif (m>1) and (n>1) and ((m,n) not in used_index):
                amn = getA_mn(COV_1, ocs, nob,m-2,n-2)
                A_mn[m,n] = amn
                A_mn[n,m] = amn
                used_index.append((m,n))
                used_index.append((n,m))
            elif ((m,n) == (0,1)) and ((m,n) not in used_index):
                amn = getA_01(COV_1, ocs_fg, cl_th, nob)
                A_mn[m,n] = amn
                A_mn[n,m] = amn
                used_index.append((m,n))
                used_index.append((n,m))             
            elif (m == 0) and (n > 1) and ((m,n) not in used_index):
                amn = getA_0n(COV_1, ocs_fg, ocs, nob,n-2)
                A_mn[m,n] = amn
                A_mn[n,m] = amn
                used_index.append((m,n))
                used_index.append((n,m))   
            elif (m == 1) and (n > 1) and ((m,n) not in used_index):
                amn = getA_1n(COV_1, ocs, cl_th, nob,n-2)
                A_mn[m,n] = amn
                A_mn[n,m] = amn
                used_index.append((m,n))
                used_index.append((n,m))
            elif (m,n) in used_index:
                #print('Indice usado', (m,n), (n,m))
                continue
            else:
                print('No deberia estar viendo este mensaje')
    return A_mn



def A_matrix_no_A(COV_1, num_param, ocs, ocs_fg, cl_th, nob):
    A_mn = np.zeros((num_param-1,num_param-1))
    used_index = []
    for m in range(num_param-1):
        for n in range(num_param-1):
            if m == n:
                if m == 0:
                    A_mn[0,0] = getA_11(COV_1, cl_th, ocs, nob)
                else:
                    amn = getA_mn(COV_1, ocs, nob,m-1,m-1)
                    A_mn[m,m] = amn
                    used_index.append((m,m))
            elif (m!=0) and (n!=0) and ((m,n) not in used_index):
                amn = getA_mn(COV_1, ocs, nob,m-1,n-1)
                A_mn[m,n] = amn
                A_mn[n,m] = amn
                used_index.append((m,n))
                used_index.append((n,m))             
            elif (m == 0) and (n != 0) and ((m,n) not in used_index):
                amn = getA_1n(COV_1, ocs, cl_th, nob,n-1)
                A_mn[m,n] = amn
                A_mn[n,m] = amn
                used_index.append((m,n))
                used_index.append((n,m))   
            elif (m,n) in used_index:
                #print('Indice usado', (m,n), (n,m))
                continue
            else:
                print('No deberia estar viendo este mensaje')
    return A_mn




def getA_00(COV_1, ocs_fg,nob):
    l_b_max = COV_1.shape[0]
    value = 0
    for l in range(l_b_max):
        for i in range(nob):
            for j in range(nob):
                if i == j:
                    continue
                a = i * nob + j
                for p in range(nob):
                    for q in range(nob):
                        if p == q:
                            continue
                        b = p * nob + q
                        value += ocs_fg[i,j,2,l] * COV_1[l,a,b] * ocs_fg[p,q,2,l]
    return value
def getA_11(COV_1, cl_th, ocs, nob):
    l_b_max = COV_1.shape[0]
    value = 0
    for l in range(l_b_max):
        for i in range(nob):
            for j in range(nob):
                if i == j:
                    continue
                a = i * nob + j
                for p in range(nob):
                    for q in range(nob):
                        if p == q:
                            continue
                        b = p * nob + q
                        value += (cl_th[l,i,j,0] - cl_th[l,i,j,1]) * COV_1[l,a,b] * (cl_th[l,p,q,0] - cl_th[l,p,q,1])
    value *= 4
    return value
def getA_mn(COV_1, ocs, nob,m,n):
    l_b_max = COV_1.shape[0]
    value1 = 0
    value2 = 0
    for l in range(l_b_max):
        for i in range(nob):
            if i == n:
                continue
            a1 = i * nob + n
            a2 = n * nob + i
            for j in range(nob):
                if j == m:
                    continue
                b1 = j * nob + m
                b2 = m * nob + j
                value1 += (ocs[i,n,0,l] * COV_1[l,a1,b1] * ocs[j,m,0,l] + ocs[n,i,1,l] * COV_1[l,a2,b2] * ocs[m,j,1,l])
                value2 += (ocs[n,i,1,l] * COV_1[l,a2,b1] * ocs[j,m,0,l] + ocs[m,j,1,l] * COV_1[l,b2,a1] * ocs[i,n,0,l])
    value = 4*(value1-value2)
    return value


def getA_01(COV_1, ocs_fg, cl_th, nob):
    l_b_max = COV_1.shape[0]
    value = 0
    for l in range(l_b_max):
        for i in range(nob):
            for j in range(nob):
                if i == j:
                    continue
                a = i * nob + j
                for p in range(nob):
                    for q in range(nob):
                        if p == q:
                            continue
                        b = p * nob + q
                        value += ocs_fg[i,j,2,l] * COV_1[l,a,b] * (cl_th[l,p,q,0]-cl_th[l,p,q,1])
    value *= 2
    return value 
def getA_0n(COV_1, ocs_fg, ocs, nob,n):
    l_b_max = COV_1.shape[0]
    value = 0
    for l in range(l_b_max):
        for i in range(nob):
            if i == n:
                continue
            a1 = i * nob + n
            a2 = n * nob + i
            for p in range(nob):
                for q in range(nob):
                    if p == q:
                        continue
                    b = p * nob + q
                    value += (ocs[i,n,0,l] * COV_1[l,a1,b] * ocs_fg[p,q,2,l] - ocs[n,i,1,l] * COV_1[l,a2,b] * ocs_fg[p,q,2,l])
    value *= 2
    return value

def getA_1n(COV_1, ocs, cl_th, nob,n):
    l_b_max = COV_1.shape[0]
    value = 0
    for l in range(l_b_max):
        for i in range(nob):
            if i == n:
                continue
            a1 = i * nob + n
            a2 = n * nob + i
            for p in range(nob):
                for q in range(nob):
                    if p == q:
                        continue
                    b = p * nob + q
                    value += (ocs[i,n,0,l] * COV_1[l,a1,b] * (cl_th[l,p,q,0] - cl_th[l,p,q,1]) - ocs[n,i,1,l] * COV_1[l,a2,b]*(cl_th[l,p,q,0]-cl_th[l,p,q,1]))
    value *= 4
    return value


def get_b_m(COV_1, num_param, ocs, ocs_fg, cl_th, nob):
    b_m = np.zeros((num_param,))
    for m in range(num_param):
        if m == 0:
            b_m[m] = get_b0(COV_1, ocs, ocs_fg,nob)
        elif m == 1:
            b_m[m] = get_b1(COV_1, ocs, cl_th,nob)
        else:
            b_m[m] = get_b_alpham(COV_1, ocs, nob,m-2)
    return b_m

def get_b_m_no_A(COV_1, num_param, ocs, cl_th, nob):
    b_m = np.zeros((num_param-1,))
    for m in range(num_param-1):
        if m == 0:
            b_m[m] = get_b1(COV_1, ocs, cl_th,nob)
        else:
            b_m[m] = get_b_alpham(COV_1, ocs, nob,m-1)
    return b_m

    
def get_b0(COV_1, ocs, ocs_fg,nob):
    l_b_max = COV_1.shape[0]
    value = 0
    for l in range(l_b_max):
        for i in range(nob):
            for j in range(nob):
                a = i * nob + j
                if i == j:
                    continue
                for p in range(nob):
                    for q in range(nob):
                        if p == q:
                            continue
    return value






def get_f_sky_matrix(nob,f_array,act_index):
    f_P = 0.9164005073512961
    f_sky = np.zeros((nob,nob,nob,nob))
    for i in range(nob):
        fi = f_array[i]
        for j in range(nob):
            fj = f_array[j]
            if i not in act_index and j not in act_index:
                f1 = f_P**2
            else:
                f1 = fi*fj
            for p in range(nob):
                fp = f_array[p]
                for q in range(nob):
                    fq = f_array[q]
                    if p not in act_index and q not in act_index:
                        f2 = f_P**2
                    else:
                        f2 = fp*fq
                    f_sky[i,j,p,q] = (f1*f2)**(1/4)
    return f_sky
