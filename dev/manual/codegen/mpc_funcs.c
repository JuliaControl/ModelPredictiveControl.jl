#include "types.h"
#include "constants.h"
// Settings
DAQPSettings daqp_settings = {(c_float)0.00000100000000000000, (c_float)0.00000000000100000000, (c_float)0.00000000001000000000, (c_float)0.00000100000000000000, (c_float)0.00000000000001000000, 10, 10000, (c_float)1000000000000000019884624838656.00000000000000000000, (c_float)0.00000100000000000000, (c_float)-1.00000000000000000000, (c_float)0.00010000000000000000,(c_float)0.00000000000000000000,(c_float)0.00000000000000000000,(c_float)0.00000000003700000000,(c_float)0.00000000100000000000,(c_float)0.00000000000000000000};

// Workspace
c_float daqp_M[40] = {
(c_float)0.67968822373856518926,
(c_float)0.52719873051750920645,
(c_float)-0.41872125210590299682,
(c_float)-0.29113215227230720972,
(c_float)0.75289580297325875424,
(c_float)0.58398203422770478266,
(c_float)-0.24918805225706475159,
(c_float)-0.17325763526279039373,
(c_float)0.79011090488375268492,
(c_float)0.61284784916764223350,
(c_float)-0.00979323884155339393,
(c_float)-0.00680912823822265017,
(c_float)0.75020905756604450154,
(c_float)0.58189806584567815850,
(c_float)0.25778855766515207382,
(c_float)0.17923746943049290170,
(c_float)0.64319623422893590359,
(c_float)0.49889379617906365327,
(c_float)0.47691595187263891020,
(c_float)0.33159426903547878362,
(c_float)0.52068316369708000924,
(c_float)0.40386679262009089753,
(c_float)0.61757691072387921327,
(c_float)0.42939424332646802807,
(c_float)0.41511375109172976572,
(c_float)0.32198210142904959419,
(c_float)0.69861630182833966973,
(c_float)0.48574001568079688829,
(c_float)0.33272501864973907937,
(c_float)0.25807745568801770952,
(c_float)0.74470648470815448139,
(c_float)0.51778599871351616013,
(c_float)0.26993020959037078432,
(c_float)0.20937079510017450601,
(c_float)0.77165202413054678754,
(c_float)0.53652092761126246589,
(c_float)0.22184451227729334866,
(c_float)0.17207322587047055307,
(c_float)0.78802186360017245637,
(c_float)0.54790269190714047109,
};
c_float daqp_Mu[10];
c_float daqp_dupper[10];
c_float daqp_dlower[10];
c_float daqp_Rinv[10] = {
(c_float)1.49692065038253518949,
(c_float)-0.38440691960413975181,
(c_float)-0.62837362292457543678,
(c_float)-0.07999098122961940949,
(c_float)1.54549025017345731392,
(c_float)-0.29380285025858626780,
(c_float)-0.56118789388703382848,
(c_float)0.38186052108230561508,
(c_float)-0.14185408053419037988,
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
daqp_lam, daqp_lam_star, daqp_u, -1,
daqp_L, daqp_D, daqp_xldl,daqp_zldl,0,
daqp_WS, 0,
0,-1,
daqp_prox_mask, 0,
0.000000,
&daqp_settings, 
NULL,
0, NULL,
NULL,
NULL,
NULL,
daqp_Mu};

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
(c_float)0.76016373607853915395,
(c_float)0.00000000000000003480,
(c_float)-1.09741131731677987737,
(c_float)-0.00000000000000059957,
(c_float)-1.17508907023199093977,
(c_float)0.00000000000000059957,
(c_float)-0.21588507545288670997,
(c_float)-0.11011818346276877612,
(c_float)-0.11011818346276880387,
(c_float)0.72596422313395048143,
(c_float)0.00000000000000000985,
(c_float)-1.04916234588373358250,
(c_float)-0.00000000000000024031,
(c_float)-1.76393032442441466401,
(c_float)0.00000000000000024031,
(c_float)-0.20830655355768115666,
(c_float)-0.10729807876118643839,
(c_float)-0.10729807876118648002,
(c_float)0.62572041892932295237,
(c_float)0.00000000000000004651,
(c_float)-0.90581801112271298493,
(c_float)-0.00000000000000032869,
(c_float)-2.39325678001189823263,
(c_float)0.00000000000000032869,
(c_float)-0.18244573965234636703,
(c_float)-0.09538488575484911636,
(c_float)-0.09538488575484910248,
(c_float)0.44967782049404092515,
(c_float)0.00000000000000002391,
(c_float)-0.65294554517713809805,
(c_float)-0.00000000000000015825,
(c_float)-2.84764528728663268708,
(c_float)0.00000000000000015825,
(c_float)-0.13486610477628777072,
(c_float)-0.07229928763778764589,
(c_float)-0.07229928763778765977,
(c_float)0.24714170995014331234,
(c_float)0.00000000000000002272,
(c_float)-0.36135576405022368229,
(c_float)-0.00000000000000012548,
(c_float)-2.99260118169340350036,
(c_float)0.00000000000000012548,
(c_float)-0.07886950716606570821,
(c_float)-0.04448295424077679944,
(c_float)-0.04448295424077679944,
(c_float)0.07486945889566412604,
(c_float)-0.00000000000000000513,
(c_float)-0.11299584651664297541,
(c_float)0.00000000000000013260,
(c_float)-2.92119202268920119536,
(c_float)-0.00000000000000013260,
(c_float)-0.03059265920932405583,
(c_float)-0.02017554826790107780,
(c_float)-0.02017554826790108127,
(c_float)-0.05185422693373691050,
(c_float)-0.00000000000000000282,
(c_float)0.06986521121834024517,
(c_float)0.00000000000000002973,
(c_float)-2.77314498657948771410,
(c_float)-0.00000000000000002973,
(c_float)0.00523750876752255776,
(c_float)-0.00197733213981172128,
(c_float)-0.00197733213981173515,
(c_float)-0.14147480121224498273,
(c_float)-0.00000000000000001926,
(c_float)0.19927047819551918506,
(c_float)0.00000000000000034921,
(c_float)-2.62065786416566837147,
(c_float)-0.00000000000000034921,
(c_float)0.03073597063646414315,
(c_float)0.01105159303601366966,
(c_float)0.01105159303601366792,
(c_float)-0.20535594199198420329,
(c_float)-0.00000000000000000147,
(c_float)0.29155399834135353743,
(c_float)0.00000000000000011522,
(c_float)-2.48681039816054472169,
(c_float)-0.00000000000000011522,
(c_float)0.04899481616435762826,
(c_float)0.02042220909914597288,
(c_float)0.02042220909914597982,
(c_float)-0.25196753069441896189,
(c_float)-0.00000000000000000062,
(c_float)0.35891423209081985135,
(c_float)0.00000000000000027471,
(c_float)-2.37513179080281355837,
(c_float)-0.00000000000000027471,
(c_float)0.06236419652619723530,
(c_float)0.02730619344195106546,
(c_float)0.02730619344195107240,
};
c_float du[10] = {
(c_float)2272500387548770916688040296448.00000000000000000000,
(c_float)2813092670308148233231994454016.00000000000000000000,
(c_float)3299074791134611541775655895040.00000000000000000000,
(c_float)3500590832463770469183017451520.00000000000000000000,
(c_float)3353956945743627231846260015104.00000000000000000000,
(c_float)3034187869205844229268950745088.00000000000000000000,
(c_float)2703279775361147475930973732864.00000000000000000000,
(c_float)2421387385970149139387223375872.00000000000000000000,
(c_float)2195256399819191174282652680192.00000000000000000000,
(c_float)2016217558711993668989366566912.00000000000000000000,
};
c_float dl[10] = {
(c_float)58.30723796384667423354,
(c_float)85.30361112983592875025,
(c_float)113.81522952779383217603,
(c_float)133.84651170219157734209,
(c_float)139.45339566391712082805,
(c_float)135.23538756094831114751,
(c_float)127.72373324722585152813,
(c_float)120.20569973917299932964,
(c_float)113.68577389624026352521,
(c_float)108.28152656981465895569,
};
c_float Uth_offset[18] = {
(c_float)0.80052884391914969076,
(c_float)-0.26643283110577042905,
(c_float)-1.29398673820900689257,
(c_float)1.29402865173813186317,
(c_float)1.29398673820900689257,
(c_float)-1.29402865173813186317,
(c_float)-0.07695757488439319838,
(c_float)0.27897920804466508349,
(c_float)-0.03645892146186487798,
(c_float)0.80052884391914969076,
(c_float)0.26643283110577031803,
(c_float)-1.29398673820900755871,
(c_float)-1.29402865173813075295,
(c_float)1.29398673820900755871,
(c_float)1.29402865173813075295,
(c_float)-0.90328848149611640217,
(c_float)-0.03645892146186484328,
(c_float)0.27897920804466502798,
};
c_float u_offset[2] = {
(c_float)-9.18973159227457792042,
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
    for(;i<N_REFERENCE;i++) parameter[i] = 0.0; // reset parameter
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

#ifdef DAQP_BNB
    daqp_node_cleanup_workspace(0, &daqp_work);
    int exitflag = daqp_bnb(&daqp_work);
#else
#ifndef DAQP_WARMSTART
    daqp_deactivate_constraints(&daqp_work);
    reset_daqp_workspace(&daqp_work);
#endif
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
