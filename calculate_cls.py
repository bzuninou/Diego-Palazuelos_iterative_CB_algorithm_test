import numpy as np
import healpy as hp
import pymaster as nmt
import os
nside = 1024
l_max = nside*3-1

frecs = [90,'90_2',100,143,150,'150_2',217,353]
splits = ['A','B']
path_PP = "/ZeusRAID/users/brunozuninou/Work_spaces_Namaster/workspace_Planck093xPlanck093_nside"+str(nside)+".fits"
mask_2048 = hp.read_map('/ZeusRAID/users/brunozuninou/Carpeta_BZ/Cosmic_Birefringence/generate_observed_power_spectra/masks/comb_0_mask_hfi_lfi_nside_2048.fits', dtype=np.double)
mask = hp.ud_grade(mask_2048, nside_out=nside)
bins = nmt.NmtBin.from_lmax_linear(l_max, nlb=1, is_Dell=False)
wkspace_P_P = nmt.NmtWorkspace()
fields = []
labels = []
fields_fg = []
def get_id_frec_split(f,s):
    if f[-2:] != '_2':
        if s == 'A':
            return (f,'0')
        else:
            return (f,'1')
    else:
        if s == 'A':
            return (f[:-2],'2')
        else:
            return (f[:-2],'3')

# ---- construir fields una vez ----
for f in frecs:
    frecuency = str(f)

    for s in splits:
        splits1 = str(s)

        if frecuency in ('90','90_2','150','150_2'):
            id_f,id_s = get_id_frec_split(frecuency,splits1)
        else:
            id_f,id_s = (frecuency,splits1)

        m = hp.read_map(
            f'maps/map_{id_f}_{id_s}.fits',
            field=(1,2),
            dtype=np.double
        )
        m_fg = hp.read_map(
            f'maps/map_{id_f}_fg_only.fits',
            field=(1,2),
            dtype=np.double
        )
        field = nmt.NmtField(
            mask,
            [m[0],m[1]],
            spin=2,
            purify_e=False,
            purify_b=False,
            lmax=l_max,
            lite=True
        )
        field_fg = nmt.NmtField(
            mask,
            [m_fg[0],m_fg[1]],
            spin=2,
            purify_e=False,
            purify_b=False,
            lmax=l_max,
            lite=True
        )
        fields.append(field)
        fields_fg.append(field_fg)
        labels.append((frecuency,splits1))

print("Fields creados:",len(fields))

# ---- cross spectra ----
c = 0

for i in range(len(fields)):
    f1 = fields[i]
    f1_fg = fields_fg[i]
    f1_label = labels[i]

    for j in range(i,len(fields)):
        f2 = fields[j]
        f2_fg = fields_fg[j]
        f2_label = labels[j]
        if (i == 0) and (j == 0) and not os.path.exists(path_PP):
            wkspace_P_P.compute_coupling_matrix(f1 ,f2 ,bins=bins,is_teb=False)
            wkspace_P_P.write_to(path_PP)
        elif (i == 0) and (j == 0) and os.path.exists(path_PP):
            wkspace_P_P.read_from(path_PP)
        
        coupled_cls = nmt.compute_coupled_cell(f1,f2)
        coupled_cls_fg_fg = nmt.compute_coupled_cell(f1_fg,f2_fg)
        coupled_cls_o_fg = nmt.compute_coupled_cell(f1,f2_fg)
        coupled_cls_fg_o = nmt.compute_coupled_cell(f1_fg,f2)

        decoupled_cls = wkspace_P_P.decouple_cell(coupled_cls)
        decoupled_cls_fg_fg = wkspace_P_P.decouple_cell(coupled_cls_fg_fg)
        decoupled_cls_fg_o = wkspace_P_P.decouple_cell(coupled_cls_fg_o)
        decoupled_cls_o_fg = wkspace_P_P.decouple_cell(coupled_cls_o_fg)

        decoupled_cls_comp = np.zeros((4,l_max+1))
        decoupled_cls_comp_fg_fg = np.zeros((4,l_max+1))
        decoupled_cls_comp_fg_o = np.zeros((4,l_max+1))
        decoupled_cls_comp_o_fg = np.zeros((4,l_max+1))

        decoupled_cls_comp[:,2:] = decoupled_cls
        decoupled_cls_comp_fg_fg[:,2:] = decoupled_cls_fg_fg
        decoupled_cls_comp_fg_o[:,2:] = decoupled_cls_fg_o
        decoupled_cls_comp_o_fg[:,2:] = decoupled_cls_o_fg

        hp.write_cl(
            'cls/Cl_sim_%s%sx%s%s.fits'%(
                f1_label[0],f1_label[1],
                f2_label[0],f2_label[1]
            ),
            decoupled_cls_comp,
            overwrite=True
        )
        hp.write_cl(
            'cls/Cl_sim_%s%sx%s%s_fg_fg.fits'%(
                f1_label[0],f1_label[1],
                f2_label[0],f2_label[1]
            ),
            decoupled_cls_comp_fg_fg,
            overwrite=True
        )        
        hp.write_cl(
            'cls/Cl_sim_%s%sx%s%s_fg_o.fits'%(
                f1_label[0],f1_label[1],
                f2_label[0],f2_label[1]
            ),
            decoupled_cls_comp_fg_o,
            overwrite=True
        )        
        hp.write_cl(
            'cls/Cl_sim_%s%sx%s%s_o_fg.fits'%(
                f1_label[0],f1_label[1],
                f2_label[0],f2_label[1]
            ),
            decoupled_cls_comp_o_fg,
            overwrite=True
        )
        c += 1
        print("done",c)
