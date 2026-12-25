#include "types.h"
#include "constants.h"
// Settings
DAQPSettings daqp_settings = {(c_float)0.00000100000000000000, (c_float)0.00000000000100000000, (c_float)0.00000000001000000000, (c_float)0.00000001000000000000, (c_float)0.00000000000001000000, 10, 10000, (c_float)1000000000000000019884624838656.00000000000000000000, (c_float)-0.00000100000000000000, (c_float)-1.00000000000000000000, (c_float)0.00010000000000000000,(c_float)0.00000000000000000000,(c_float)0.00000000000000000000,(c_float)0.00000000003700000000,(c_float)0.00000000100000000000,(c_float)0.00000000000000000000,(c_float)0.00000000000000000000,0,0};

// Workspace
c_float daqp_M[40] = {
(c_float)0.67968822373856507824,
(c_float)0.52719873051750920645,
(c_float)-0.41872125210590294131,
(c_float)-0.29113215227230726523,
(c_float)0.75289580297325875424,
(c_float)0.58398203422770489368,
(c_float)-0.24918805225706475159,
(c_float)-0.17325763526279042148,
(c_float)0.79011090488375268492,
(c_float)0.61284784916764234453,
(c_float)-0.00979323884155335056,
(c_float)-0.00680912823822266838,
(c_float)0.75020905756604439052,
(c_float)0.58189806584567815850,
(c_float)0.25778855766515212933,
(c_float)0.17923746943049287395,
(c_float)0.64319623422893590359,
(c_float)0.49889379617906359776,
(c_float)0.47691595187263891020,
(c_float)0.33159426903547889465,
(c_float)0.52068316369707989821,
(c_float)0.40386679262009078650,
(c_float)0.61757691072387921327,
(c_float)0.42939424332646802807,
(c_float)0.41511375109172976572,
(c_float)0.32198210142904953868,
(c_float)0.69861630182833966973,
(c_float)0.48574001568079699931,
(c_float)0.33272501864973907937,
(c_float)0.25807745568801770952,
(c_float)0.74470648470815448139,
(c_float)0.51778599871351627115,
(c_float)0.26993020959037078432,
(c_float)0.20937079510017442274,
(c_float)0.77165202413054667652,
(c_float)0.53652092761126235487,
(c_float)0.22184451227729329315,
(c_float)0.17207322587047049756,
(c_float)0.78802186360017245637,
(c_float)0.54790269190714058212,
};
c_float daqp_Mu[10];
c_float daqp_dupper[10];
c_float daqp_dlower[10];
c_float daqp_Rinv[10] = {
(c_float)1.49692065038253496745,
(c_float)-0.38440691960413958528,
(c_float)-0.62837362292457554780,
(c_float)-0.07999098122961909030,
(c_float)1.54549025017345709188,
(c_float)-0.29380285025858610126,
(c_float)-0.56118789388703427257,
(c_float)0.38186052108230561508,
(c_float)-0.14185408053419032437,
(c_float)0.40735738329561493876,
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
(c_float)0.76016373607853937600,
(c_float)-0.00000000000000000544,
(c_float)-1.09741131731678009942,
(c_float)-0.00000000000000022118,
(c_float)-1.17508907023199071773,
(c_float)0.00000000000000022118,
(c_float)-0.21588507545288823652,
(c_float)-0.11011818346276876224,
(c_float)-0.11011818346276881775,
(c_float)0.72596422313395059245,
(c_float)0.00000000000000001629,
(c_float)-1.04916234588373424863,
(c_float)-0.00000000000000020736,
(c_float)-1.76393032442441399787,
(c_float)0.00000000000000020736,
(c_float)-0.20830655355768271098,
(c_float)-0.10729807876118643839,
(c_float)-0.10729807876118648002,
(c_float)0.62572041892932317442,
(c_float)0.00000000000000003478,
(c_float)-0.90581801112271376208,
(c_float)-0.00000000000000029268,
(c_float)-2.39325678001189778854,
(c_float)0.00000000000000029268,
(c_float)-0.18244573965234783808,
(c_float)-0.09538488575484908860,
(c_float)-0.09538488575484908860,
(c_float)0.44967782049404131373,
(c_float)0.00000000000000000531,
(c_float)-0.65294554517713876418,
(c_float)0.00000000000000005734,
(c_float)-2.84764528728663313117,
(c_float)-0.00000000000000005734,
(c_float)-0.13486610477628857563,
(c_float)-0.07229928763778763201,
(c_float)-0.07229928763778763201,
(c_float)0.24714170995014336785,
(c_float)0.00000000000000003192,
(c_float)-0.36135576405022373780,
(c_float)-0.00000000000000017964,
(c_float)-2.99260118169340394445,
(c_float)0.00000000000000017964,
(c_float)-0.07886950716606645762,
(c_float)-0.04448295424077679944,
(c_float)-0.04448295424077677862,
(c_float)0.07486945889566429257,
(c_float)0.00000000000000001813,
(c_float)-0.11299584651664330848,
(c_float)0.00000000000000011461,
(c_float)-2.92119202268920075127,
(c_float)-0.00000000000000011461,
(c_float)-0.03059265920932405583,
(c_float)-0.02017554826790107086,
(c_float)-0.02017554826790104311,
(c_float)-0.05185422693373676478,
(c_float)0.00000000000000003088,
(c_float)0.06986521121834024517,
(c_float)-0.00000000000000017836,
(c_float)-2.77314498657948771410,
(c_float)0.00000000000000017836,
(c_float)0.00523750876752255776,
(c_float)-0.00197733213981172691,
(c_float)-0.00197733213981169222,
(c_float)-0.14147480121224498273,
(c_float)0.00000000000000002871,
(c_float)0.19927047819551865770,
(c_float)-0.00000000000000001514,
(c_float)-2.62065786416566748329,
(c_float)0.00000000000000001514,
(c_float)0.03073597063646414315,
(c_float)0.01105159303601366098,
(c_float)0.01105159303601369915,
(c_float)-0.20535594199198406451,
(c_float)0.00000000000000003627,
(c_float)0.29155399834135353743,
(c_float)-0.00000000000000012304,
(c_float)-2.48681039816054472169,
(c_float)0.00000000000000012304,
(c_float)0.04899481616435762826,
(c_float)0.02042220909914597635,
(c_float)0.02042220909914600410,
(c_float)-0.25196753069441890638,
(c_float)0.00000000000000002967,
(c_float)0.35891423209081979584,
(c_float)-0.00000000000000018677,
(c_float)-2.37513179080281311428,
(c_float)0.00000000000000018677,
(c_float)0.06236419652619811654,
(c_float)0.02730619344195107587,
(c_float)0.02730619344195110015,
};
c_float du[10] = {
(c_float)2272500387548770916688040296448.00000000000000000000,
(c_float)2813092670308148233231994454016.00000000000000000000,
(c_float)3299074791134611541775655895040.00000000000000000000,
(c_float)3500590832463772158032877715456.00000000000000000000,
(c_float)3353956945743627794796213436416.00000000000000000000,
(c_float)3034187869205844229268950745088.00000000000000000000,
(c_float)2703279775361147475930973732864.00000000000000000000,
(c_float)2421387385970149139387223375872.00000000000000000000,
(c_float)2195256399819191174282652680192.00000000000000000000,
(c_float)2016217558711993387514389856256.00000000000000000000,
};
c_float dl[10] = {
(c_float)58.30723796384667423354,
(c_float)85.30361112983592875025,
(c_float)113.81522952779383217603,
(c_float)133.84651170219160576380,
(c_float)139.45339566391712082805,
(c_float)135.23538756094828272580,
(c_float)127.72373324722583731727,
(c_float)120.20569973917295669708,
(c_float)113.68577389624022089265,
(c_float)108.28152656981458790142,
};
c_float Uth_offset[18] = {
(c_float)0.80052884391914957973,
(c_float)-0.26643283110577042905,
(c_float)-1.29398673820900755871,
(c_float)1.29402865173813119704,
(c_float)1.29398673820900755871,
(c_float)-1.29402865173813119704,
(c_float)-0.07695757488439282368,
(c_float)0.27897920804466486144,
(c_float)-0.03645892146186479471,
(c_float)0.80052884391914957973,
(c_float)0.26643283110577048456,
(c_float)-1.29398673820900733666,
(c_float)-1.29402865173813075295,
(c_float)1.29398673820900733666,
(c_float)1.29402865173813075295,
(c_float)-0.90328848149611395968,
(c_float)-0.03645892146186480165,
(c_float)0.27897920804466491695,
};
c_float u_offset[2] = {
(c_float)-9.18973159227458324949,
(c_float)-70.30483256432800942548,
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
(c_float)0.77880078307140510052,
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
(c_float)-0.05282297048960196001,
(c_float)0.00000000000000000000,
(c_float)0.60062255811881959389,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)-0.02421297636360760994,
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
