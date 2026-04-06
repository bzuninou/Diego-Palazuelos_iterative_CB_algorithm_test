import numpy as np
import healpy as hp
import matplotlib.pyplot as plt
import pysm3
import pysm3.units as u
import camb
nside = 1024
l_max = 3*nside-1
index_act = [0,3]
with_alpha = 0 #0 or 1 depending of if i want to apply miscalibrations or not, 0 for no, 1 for yes
with_beams = 1 #0 or 1 depending of if i want to apply beams or not, 0 for no, 1 for yes
splits_ACT = ['0','1','2','3']
splits_Planck = ['A','B']
freq = np.array([90.,100., 143.,150., 217., 353.]) #GHz
alphas = np.radians(np.array([0.34, -0.27, 0.91, -0.63, 0.72, 0.11, -0.84, -0.09, 0.18, 0.79, -0.12, -0.88, 0.57, -0.33, -0.71, 0.28]))
sig = 10**(-6)*60*np.array([0.25, 1.96, 1.17,0.27, 1.75, 7.31]) #From Planck2018 .I.: μKCMB-arcmin
beams = np.deg2rad(np.array([2.2, 9.66, 7.22, 1.4, 4.90, 4.92])/60) #From Planck2018 .I.: radians
sky_dust = pysm3.Sky(nside=nside, preset_strings=['d12','s7'])
#Now let's generate a CMB with a 0.3deg rotation
beta_P = np.radians(0.3)
beta_A = np.radians(0.3)

cp = camb.set_params(tau=0.0544, ns=0.9649, H0=67.36, ombh2=0.02237, omch2=0.12, As=2.1e-09, lmax=3*nside-1)
camb_results = camb.get_results(cp)
all_cls_th = camb_results.get_cmb_power_spectra(lmax=3*nside-1, raw_cl=True, CMB_unit='K')['total']

(cmb_map, alms_cmb) = hp.synfast(all_cls_th.T, nside, alm=True, pol=True, pixwin=False, new=True)
alms_E_o_P = np.cos(2*beta_P) * alms_cmb[1] - np.sin(2*beta_P)*alms_cmb[2]
alms_B_o_P = np.sin(2*beta_P) * alms_cmb[1] + np.cos(2*beta_P)*alms_cmb[2]


alms_E_o_A = np.cos(2*beta_A) * alms_cmb[1] - np.sin(2*beta_A)*alms_cmb[2]
alms_B_o_A = np.sin(2*beta_A) * alms_cmb[1] + np.cos(2*beta_A)*alms_cmb[2]


cmb_map_o_P = hp.alm2map((alms_cmb[0], alms_E_o_P, alms_B_o_P), nside, pol=True)
cmb_map_o_A = hp.alm2map((alms_cmb[0], alms_E_o_A, alms_B_o_A), nside, pol=True)

c = 0
for i,nu in enumerate(freq):
    beam_test = beams[i]
    splits = splits_ACT if i in index_act else splits_Planck
    cmb_map_o = cmb_map_o_A if i in index_act else cmb_map_o_P
    model_dust = sky_dust.get_emission(nu * u.GHz).to(u.K_CMB, equivalencies=u.cmb_equivalencies(nu * u.GHz)).value

    alm_fg = hp.map2alm(model_dust.copy(), lmax=l_max)
    bl = hp.gauss_beam(fwhm=beam_test, lmax=l_max, pol=True)
    alms_T_fg = hp.almxfl(alm_fg[0], bl[:,0])
    alms_E_fg = hp.almxfl(alm_fg[1], bl[:,1])
    alms_B_fg = hp.almxfl(alm_fg[2], bl[:,2])

    fg_smooth = hp.alm2map((alms_T_fg, alms_E_fg, alms_B_fg), nside=nside, pol=True, pixwin=False)    
    hp.write_map(f'maps/map_{int(nu)}_fg_only.fits', fg_smooth, dtype=np.single, overwrite=True)
    
    sky_nu = cmb_map_o + model_dust
    alm_dust_rotated= hp.map2alm(sky_nu.copy(), lmax=l_max)
    for spl in splits:
    # here the sigma is in uK-arcmin, but we need to do them in uK-pixel. 
    # the sqrt(2) factor is because we are doing 2 splits 
        if with_alpha == 1:
            alpha = alphas[c]
            alms_T_nu = alm_dust_rotated.copy()[0]
            alms_E_nu = np.cos(2*alpha) * alm_dust_rotated.copy()[1] - np.sin(2*alpha)*alm_dust_rotated.copy()[2]
            alms_B_nu = np.sin(2*alpha) * alm_dust_rotated.copy()[1] + np.cos(2*alpha)*alm_dust_rotated.copy()[2]
            if with_beams == 1:
            # Aplicamos el beam en espacio de alms es más eficiente
                alms_T_out = hp.almxfl(alms_T_nu, bl[:,0])
                alms_E_out = hp.almxfl(alms_E_nu, bl[:,1])
                alms_B_out = hp.almxfl(alms_B_nu, bl[:,2])
            else:
                alms_T_out, alms_E_out, alms_B_out = alms_T_nu, alms_E_nu, alms_B_nu
        else:
            alpha = 0
            if with_beams == 1:
                alms_T_out = hp.almxfl(alms_dust_rotated[0], bl[:,0])
                alms_E_out = hp.almxfl(alms_dust_rotated[1], bl[:,1])
                alms_B_out = hp.almxfl(alms_dust_rotated[2], bl[:,2])
            else:
                alms_T_out, alms_E_out, alms_B_out = alm_dust_rotated
        map_to_save = hp.alm2map((alms_T_out, alms_E_out, alms_B_out), nside=nside, pol=True, pixwin=False) 
        np.random.seed((c+1)*10)
        noise = np.random.normal(loc = 0.0, scale=np.sqrt(len(splits))*sig[i]*(1.0/hp.nside2resol(nside, arcmin=True)), size=(3,12*nside**2))
        total_nu = map_to_save + noise
        hp.write_map(f'maps/map_{int(nu)}_{spl}.fits', total_nu, dtype=np.single, overwrite=True)
        print(c, ' Alpha = '+str(np.degrees(alpha))+' '+str(nu)+' '+str(spl))
        c += 1

