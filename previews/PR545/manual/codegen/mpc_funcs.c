#include "types.h"
#include "constants.h"
// Settings
DAQPSettings daqp_settings = {(c_float)0.00000100000000000000, (c_float)0.00000000000100000000, (c_float)0.00000000001000000000, (c_float)0.00000001000000000000, (c_float)0.00000000000001000000, 10, 10000, (c_float)1000000000000000019884624838656.00000000000000000000, (c_float)-0.00000100000000000000, (c_float)-1.00000000000000000000, (c_float)0.00010000000000000000,(c_float)0.00000000000000000000,(c_float)0.00000000000000000000,(c_float)0.00000000003700000000,(c_float)0.00000000100000000000,(c_float)0.00000000000000000000,(c_float)0.00000000000000000000,0,0};

// Workspace
c_float daqp_M[40] = {
(c_float)0.67968822373856507824,
(c_float)0.52719873051750931747,
(c_float)-0.41872125210590288580,
(c_float)-0.29113215227230720972,
(c_float)0.75289580297325875424,
(c_float)0.58398203422770500470,
(c_float)-0.24918805225706461282,
(c_float)-0.17325763526279033822,
(c_float)0.79011090488375268492,
(c_float)0.61284784916764234453,
(c_float)-0.00979323884155325862,
(c_float)-0.00680912823822260507,
(c_float)0.75020905756604416847,
(c_float)0.58189806584567815850,
(c_float)0.25778855766515229586,
(c_float)0.17923746943049276292,
(c_float)0.64319623422893590359,
(c_float)0.49889379617906365327,
(c_float)0.47691595187263902123,
(c_float)0.33159426903547889465,
(c_float)0.52068316369707989821,
(c_float)0.40386679262009089753,
(c_float)0.61757691072387943532,
(c_float)0.42939424332646791704,
(c_float)0.41511375109172971021,
(c_float)0.32198210142904953868,
(c_float)0.69861630182833966973,
(c_float)0.48574001568079677726,
(c_float)0.33272501864973902386,
(c_float)0.25807745568801765401,
(c_float)0.74470648470815448139,
(c_float)0.51778599871351616013,
(c_float)0.26993020959037072881,
(c_float)0.20937079510017445050,
(c_float)0.77165202413054689856,
(c_float)0.53652092761126235487,
(c_float)0.22184451227729329315,
(c_float)0.17207322587047055307,
(c_float)0.78802186360017256739,
(c_float)0.54790269190714036007,
};
c_float daqp_Mu[10];
c_float daqp_dupper[10];
c_float daqp_dlower[10];
c_float daqp_Rinv[10] = {
(c_float)1.49692065038253496745,
(c_float)-0.38440691960413936323,
(c_float)-0.62837362292457543678,
(c_float)-0.07999098122961932622,
(c_float)1.54549025017345709188,
(c_float)-0.29380285025858599024,
(c_float)-0.56118789388703393950,
(c_float)0.38186052108230567059,
(c_float)-0.14185408053419018559,
(c_float)0.40735738329561477222,
};
c_float* const daqp_RinvD = NULL;
int daqp_sense[10] = {
(int)8,
(int)8,
(int)8,
(int)8,
(int)8,
(int)8,
(int)8,
(int)8,
(int)8,
(int)8,
};
c_float daqp_x[5];
c_float daqp_xold[5];

c_float daqp_lam[15];
c_float daqp_lam_star[15];
c_float daqp_u[5];

c_float daqp_L[120];
c_float daqp_D[15];
c_float daqp_xldl[15];
c_float daqp_zldl[15];

int daqp_WS[15];

int daqp_prox_mask[4];

DAQPWorkspace daqp_work= {
NULL,
4, 10, 0,
daqp_M, daqp_dupper, daqp_dlower, daqp_Rinv, NULL, daqp_sense,
NULL,
daqp_RinvD,
daqp_x, daqp_xold,
daqp_lam, daqp_lam_star, daqp_u, -1, 0.000000,
daqp_L, daqp_D, daqp_xldl,daqp_zldl,0,
daqp_WS, 0,
0,-1,
daqp_prox_mask, 0,
0.000000,
&daqp_settings, 
NULL,
1, NULL,
NULL,
NULL,
NULL,
daqp_Mu,
NULL, NULL, NULL, NULL,
512};

c_float mpc_parameter[9] = {
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
};
c_float Dth[90] = {
(c_float)0.76016373607853926497,
(c_float)-0.00000000000000004108,
(c_float)-1.09741131731677987737,
(c_float)0.00000000000000055147,
(c_float)-1.17508907023199093977,
(c_float)-0.00000000000000055147,
(c_float)-0.21588507545288679323,
(c_float)-0.11011818346276877612,
(c_float)-0.11011818346276881775,
(c_float)0.72596422313395048143,
(c_float)0.00000000000000001207,
(c_float)-1.04916234588373402659,
(c_float)0.00000000000000002431,
(c_float)-1.76393032442441421992,
(c_float)-0.00000000000000002431,
(c_float)-0.20830655355768162851,
(c_float)-0.10729807876118645227,
(c_float)-0.10729807876118645227,
(c_float)0.62572041892932284135,
(c_float)0.00000000000000002306,
(c_float)-0.90581801112271298493,
(c_float)-0.00000000000000048353,
(c_float)-2.39325678001189823263,
(c_float)0.00000000000000048353,
(c_float)-0.18244573965234672785,
(c_float)-0.09538488575484907472,
(c_float)-0.09538488575484911636,
(c_float)0.44967782049404120270,
(c_float)0.00000000000000005486,
(c_float)-0.65294554517713787600,
(c_float)-0.00000000000000079914,
(c_float)-2.84764528728663357526,
(c_float)0.00000000000000079914,
(c_float)-0.13486610477628779847,
(c_float)-0.07229928763778761813,
(c_float)-0.07229928763778764589,
(c_float)0.24714170995014275722,
(c_float)0.00000000000000005083,
(c_float)-0.36135576405022290514,
(c_float)-0.00000000000000114340,
(c_float)-2.99260118169340438854,
(c_float)0.00000000000000114340,
(c_float)-0.07886950716606570821,
(c_float)-0.04448295424077676474,
(c_float)-0.04448295424077680638,
(c_float)0.07486945889566377910,
(c_float)0.00000000000000006416,
(c_float)-0.11299584651664228152,
(c_float)-0.00000000000000133042,
(c_float)-2.92119202268920119536,
(c_float)0.00000000000000133042,
(c_float)-0.03059265920932405236,
(c_float)-0.02017554826790104311,
(c_float)-0.02017554826790108127,
(c_float)-0.05185422693373690356,
(c_float)0.00000000000000005668,
(c_float)0.06986521121834023129,
(c_float)-0.00000000000000089114,
(c_float)-2.77314498657948727001,
(c_float)0.00000000000000089114,
(c_float)0.00523750876752255689,
(c_float)-0.00197733213981171998,
(c_float)-0.00197733213981172431,
(c_float)-0.14147480121224523253,
(c_float)0.00000000000000008620,
(c_float)0.19927047819551968466,
(c_float)-0.00000000000000133816,
(c_float)-2.62065786416566837147,
(c_float)0.00000000000000133816,
(c_float)0.03073597063646413968,
(c_float)0.01105159303601368527,
(c_float)0.01105159303601367139,
(c_float)-0.20535594199198442533,
(c_float)0.00000000000000005835,
(c_float)0.29155399834135448112,
(c_float)-0.00000000000000119486,
(c_float)-2.48681039816054516578,
(c_float)0.00000000000000119486,
(c_float)0.04899481616435810705,
(c_float)0.02042220909914598329,
(c_float)0.02042220909914596941,
(c_float)-0.25196753069441912842,
(c_float)0.00000000000000007651,
(c_float)0.35891423209082018442,
(c_float)-0.00000000000000116004,
(c_float)-2.37513179080281311428,
(c_float)0.00000000000000116004,
(c_float)0.06236419652619810960,
(c_float)0.02730619344195108281,
(c_float)0.02730619344195107240,
};
c_float du[10] = {
(c_float)2272500387548770916688040296448.00000000000000000000,
(c_float)2813092670308148233231994454016.00000000000000000000,
(c_float)3299074791134611541775655895040.00000000000000000000,
(c_float)3500590832463771595082924294144.00000000000000000000,
(c_float)3353956945743627231846260015104.00000000000000000000,
(c_float)3034187869205843666318997323776.00000000000000000000,
(c_float)2703279775361147475930973732864.00000000000000000000,
(c_float)2421387385970148857912246665216.00000000000000000000,
(c_float)2195256399819190892807675969536.00000000000000000000,
(c_float)2016217558711993106039413145600.00000000000000000000,
};
c_float dl[10] = {
(c_float)58.30723796384668133896,
(c_float)85.30361112983592875025,
(c_float)113.81522952779383217603,
(c_float)133.84651170219157734209,
(c_float)139.45339566391709240634,
(c_float)135.23538756094825430409,
(c_float)127.72373324722582310642,
(c_float)120.20569973917294248622,
(c_float)113.68577389624020668180,
(c_float)108.28152656981457369056,
};
c_float Uth_offset[18] = {
(c_float)0.80052884391914946871,
(c_float)-0.26643283110577026251,
(c_float)-1.29398673820900689257,
(c_float)1.29402865173813053090,
(c_float)1.29398673820900689257,
(c_float)-1.29402865173813053090,
(c_float)-0.07695757488439290694,
(c_float)0.27897920804466486144,
(c_float)-0.03645892146186476002,
(c_float)0.80052884391914980178,
(c_float)0.26643283110577031803,
(c_float)-1.29398673820900844689,
(c_float)-1.29402865173813119704,
(c_float)1.29398673820900844689,
(c_float)1.29402865173813119704,
(c_float)-0.90328848149611629115,
(c_float)-0.03645892146186476696,
(c_float)0.27897920804466486144,
};
c_float u_offset[2] = {
(c_float)-9.18973159227459923670,
(c_float)-70.30483256432802363634,
};
c_float uscaling[2] = {
(c_float)1.00000000000000000000,
(c_float)1.00000000000000000000,
};
#include "mpc_funcs.h"
#if N_AFFINE_PARAMETER > 0
void mpc_update_parameter(c_float* parameter, c_float* control, c_float* state, c_float* reference, c_float* disturbance, c_float* affine_parameter){
#else
void mpc_update_parameter(c_float* parameter, c_float* control, c_float* state, c_float* reference, c_float* disturbance){
#endif
    int i,j;
    // update parameter
    for(i=0,j=0;j<N_STATE;i++, j++) parameter[i] = state[j];
#ifdef N_PREVIEW_HORIZON
    int disp = 0;
    for(j=0;j<N_REFERENCE;j++) parameter[N_STATE+j] = 0.0; // reset the condensed reference
    for(i=0;i<N_REFERENCE*N_PREVIEW_HORIZON;i++)
        for(j=0;j<N_REFERENCE;j++)
            parameter[N_STATE+j] += reference[i]*traj2setpoint[disp++];
    i = N_STATE + N_REFERENCE; // Setup i for remaining parameters
#else
    for(j=0;j<N_REFERENCE;i++, j++) parameter[i] = reference[j];
#endif
#ifdef N_DISTURBANCE_PREVIEW_HORIZON
    for(j=0;j<N_DISTURBANCE_BASE*N_DISTURBANCE_PREVIEW_HORIZON;i++, j++) parameter[i] = disturbance[j];
#else
    // If a disturbance trajectory is passed in column-major form, use the first column only.
    for(j=0;j<N_DISTURBANCE_BASE;i++, j++) parameter[i] = disturbance[j];
#endif
    for(j=0;j<N_CONTROL_PREV;i++, j++) parameter[i] = control[j];
#if N_AFFINE_PARAMETER > 0
    for(j=0;j<N_AFFINE_PARAMETER;i++, j++) parameter[i] = affine_parameter[j];
#endif
}
void mpc_update_qp(c_float* th, c_float* dupper, c_float* dlower){
    int i,j,disp;
    c_float b_shift_th;
    for(i =0,disp=0; i < N_CONSTR; i++){
        b_shift_th = 0;
        for(j = 0; j < N_THETA; j++) b_shift_th += Dth[disp++]*th[j];
        dupper[i] = du[i] + b_shift_th;
        dlower[i] = dl[i] + b_shift_th;
    }
}

// Assumes that x is stacked such that the first
// N_CONTROL elements are the controls at the first time step
void mpc_get_solution(c_float* th, c_float* control, c_float* xstar){
    int i,j,disp;
    c_float ctr_shift_th;
    for(i = 0, disp=0; i < N_CONTROL; i++){
        ctr_shift_th = u_offset[i];
        for(j = 0; j < N_THETA; j++) ctr_shift_th += Uth_offset[disp++]*th[j];
        control[i] = uscaling[i]*xstar[i]+ctr_shift_th;
    }
}

#include"daqp.h"
#ifdef DAQP_BNB
#include "bnb.h"
#endif

#if N_AFFINE_PARAMETER > 0
int mpc_compute_control(c_float* control, c_float* state, c_float* reference, c_float* disturbance, c_float* affine_parameter){
    mpc_update_parameter(mpc_parameter, control, state, reference, disturbance, affine_parameter);
#else
int mpc_compute_control(c_float* control, c_float* state, c_float* reference, c_float* disturbance){
    mpc_update_parameter(mpc_parameter, control, state, reference, disturbance);
#endif
    // update problem
    mpc_update_qp(mpc_parameter,daqp_work.dupper,daqp_work.dlower);
    daqp_work.reuse_ind=0; // clear workspace cache

#if !defined(DAQP_WARMSTART)
    daqp_deactivate_constraints(&daqp_work);
    reset_daqp_workspace(&daqp_work);
#endif
// Ensure equalities are activiated on the first round
#if N_EQUALITY > 0
    if(daqp_work.n_active == 0) daqp_activate_constraints(&daqp_work);
#endif
#ifdef DAQP_BNB
    int exitflag = daqp_bnb(&daqp_work);
#else
    int exitflag = daqp_ldp(&daqp_work);
#endif

    ldp2qp_solution(&daqp_work);
    mpc_get_solution(mpc_parameter,control,daqp_work.x);
    return exitflag;
}
c_float MPC_PLANT_DYNAMICS[32] = {
(c_float)16.10029334872151096647,
(c_float)0.89483931681436967853,
(c_float)0.00000000000000000000,
(c_float)-0.00000000000000000000,
(c_float)-0.00000000000000000000,
(c_float)-0.27321546935424850799,
(c_float)-0.27321546935424850799,
(c_float)-0.25858372872757856564,
(c_float)9.03975210999746892071,
(c_float)0.00000000000000000000,
(c_float)0.77880078307140498950,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)0.51083770975303532946,
(c_float)-0.51083770975303532946,
(c_float)-0.45198760549987349044,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)1.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)1.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
};
c_float MPC_MEASUREMENT_FUNCTION[12] = {
(c_float)47.96495364948553685736,
(c_float)-0.73131034097352598522,
(c_float)0.00000000000000000000,
(c_float)1.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)0.10175231752572314048,
(c_float)28.29499364217283030598,
(c_float)0.00000000000000000000,
(c_float)-0.32042939940024228740,
(c_float)0.00000000000000000000,
(c_float)1.00000000000000000000,
(c_float)0.08525031789135840976,
};
c_float K_TRANSPOSE_OBSERVER[8] = {
(c_float)-0.05282297048960132857,
(c_float)0.00000000000000000000,
(c_float)0.60062255811882014900,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)-0.02421297636360759259,
(c_float)0.00000000000000000000,
(c_float)0.61455885915734254077,
};
void mpc_predict_state(c_float* state, c_float* control, c_float* disturbance){
    int i,j,disp=0;
    c_float state_old[N_OBSERVER_STATE];
    for(i=0;i<N_OBSERVER_STATE;i++) state_old[i] = state[i];
    for(i=0,disp=0;i<N_OBSERVER_STATE;i++){
        state[i] = MPC_PLANT_DYNAMICS[disp++];
        for(j=0;j<N_OBSERVER_STATE;j++) state[i] += MPC_PLANT_DYNAMICS[disp++]*state_old[j];
        for(j=0;j<N_OBSERVER_CONTROL;j++) state[i] += MPC_PLANT_DYNAMICS[disp++]*control[j];
        for(j=0;j<N_OBSERVER_DISTURBANCE;j++) state[i] += MPC_PLANT_DYNAMICS[disp++]*disturbance[j];
    }
}

void mpc_correct_state(c_float* state, c_float* measurement, c_float* disturbance){
    int i,j,disp_C=0,disp_K=0;
    c_float innovation, state_old[N_OBSERVER_STATE];
    for(i=0;i<N_OBSERVER_STATE;i++) state_old[i] = state[i];
    for(j=0;j<N_MEASUREMENT;j++){
        innovation = measurement[j]-MPC_MEASUREMENT_FUNCTION[disp_C++];
        for(i=0;i<N_OBSERVER_STATE;i++) innovation -= MPC_MEASUREMENT_FUNCTION[disp_C++]*state_old[i];
        for(i=0;i<N_OBSERVER_DISTURBANCE;i++) innovation -= MPC_MEASUREMENT_FUNCTION[disp_C++]*disturbance[i];
        for(i=0;i<N_OBSERVER_STATE;i++) state[i] += K_TRANSPOSE_OBSERVER[disp_K++]*innovation;
    }
}
