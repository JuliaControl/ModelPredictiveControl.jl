#include "types.h"
#include "constants.h"
// Settings
DAQPSettings daqp_settings = {(c_float)0.00000100000000000000, (c_float)0.00000000000100000000, (c_float)0.00000000001000000000, (c_float)0.00000100000000000000, (c_float)0.00000000000001000000, 10, 10000, (c_float)1000000000000000019884624838656.00000000000000000000, (c_float)0.00000100000000000000, (c_float)-1.00000000000000000000, (c_float)0.00010000000000000000,(c_float)0.00000000000000000000,(c_float)0.00000000000000000000,(c_float)0.00000000003700000000,(c_float)0.00000000100000000000,(c_float)0.00000000000000000000};

// Workspace
c_float daqp_M[40] = {
(c_float)0.72554640983888696315,
(c_float)0.07008916308657149596,
(c_float)-0.68228369853203407747,
(c_float)-0.05620383532441861757,
(c_float)0.82378637130070431205,
(c_float)0.07957933020357919884,
(c_float)-0.55939228610817859355,
(c_float)-0.04608052632331493398,
(c_float)0.92842422492212151042,
(c_float)0.08968754587117409860,
(c_float)-0.35931670782625396710,
(c_float)-0.02959909069999691611,
(c_float)0.99354441801695780878,
(c_float)0.09597828037438294047,
(c_float)-0.06027442427178587858,
(c_float)-0.00496516892215576044,
(c_float)0.95242481411529344992,
(c_float)0.09200604843327422899,
(c_float)0.28957356700543562811,
(c_float)0.02385392632023296614,
(c_float)0.81133509041577167586,
(c_float)0.07837651278935754695,
(c_float)0.57734787971745804569,
(c_float)0.04755963718077809571,
(c_float)0.64812066474673535321,
(c_float)0.06260968885684183027,
(c_float)0.75639752405296778459,
(c_float)0.06230903944083546198,
(c_float)0.51047434281773107489,
(c_float)0.04931279237286459449,
(c_float)0.85557984078818660745,
(c_float)0.07047928681575370280,
(c_float)0.40545754017242280343,
(c_float)0.03916796950885034073,
(c_float)0.91019138497838303348,
(c_float)0.07497797005130772685,
(c_float)0.32680967978679509311,
(c_float)0.03157043661746383040,
(c_float)0.94137413015987436715,
(c_float)0.07754668139369398638,
};
c_float daqp_Mu[10];
c_float daqp_dupper[10];
c_float daqp_dlower[10];
c_float daqp_Rinv[10] = {
(c_float)0.23484638985519201704,
(c_float)-1.20419378851075120629,
(c_float)-0.13447944166200154203,
(c_float)0.28295396552235557719,
(c_float)1.22688039641844981453,
(c_float)-0.08636358269101963858,
(c_float)-0.30114614129907318896,
(c_float)0.05491677241432384171,
(c_float)-0.33106781740845714346,
(c_float)0.33559164413913250558,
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

c_float mpc_parameter[11] = {
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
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
c_float Dth[110] = {
(c_float)-0.00005258563551011479,
(c_float)-0.00000000000000000031,
(c_float)0.02759954818003920035,
(c_float)-0.00000000000000003326,
(c_float)-0.01619280563021019068,
(c_float)0.00000000000000144677,
(c_float)-1.53003795624512162199,
(c_float)-0.00000000000000144677,
(c_float)-0.03038581911464859064,
(c_float)-0.01618410529433550113,
(c_float)-0.01618410529433537970,
(c_float)-0.00000917360078502814,
(c_float)-0.00000000000000000037,
(c_float)0.02697221027506959204,
(c_float)-0.00000000000000002994,
(c_float)-0.01584921961616626851,
(c_float)0.00000000000000172537,
(c_float)-1.94605886529806060281,
(c_float)-0.00000000000000172537,
(c_float)-0.03079153937511793296,
(c_float)-0.01598224148362023880,
(c_float)-0.01598224148362007574,
(c_float)0.00003349151209977995,
(c_float)0.00000000000000000001,
(c_float)0.02491474995205732179,
(c_float)0.00000000000000003895,
(c_float)-0.01466824567023812358,
(c_float)-0.00000000000000003255,
(c_float)-2.45629030511251267299,
(c_float)0.00000000000000003255,
(c_float)-0.02960262404440865136,
(c_float)-0.01499814219911074602,
(c_float)-0.01499814219911067663,
(c_float)0.00006705687031742672,
(c_float)0.00000000000000000019,
(c_float)0.02011877062739548042,
(c_float)0.00000000000000014545,
(c_float)-0.01187719077462474904,
(c_float)-0.00000000000000090652,
(c_float)-2.94314826728402501033,
(c_float)0.00000000000000090652,
(c_float)-0.02512045323350618753,
(c_float)-0.01244546273598410267,
(c_float)-0.01244546273598394308,
(c_float)0.00007740175635180539,
(c_float)0.00000000000000000066,
(c_float)0.01228987168570964614,
(c_float)0.00000000000000017279,
(c_float)-0.00729349995997778493,
(c_float)-0.00000000000000310517,
(c_float)-3.15833234742482504842,
(c_float)0.00000000000000310517,
(c_float)-0.01661460535628635909,
(c_float)-0.00806882886093327964,
(c_float)-0.00806882886093334382,
(c_float)0.00006111712006626917,
(c_float)0.00000000000000000045,
(c_float)0.00382064003518467823,
(c_float)0.00000000000000016372,
(c_float)-0.00231746179602863303,
(c_float)-0.00000000000000213349,
(c_float)-3.01127196600133384408,
(c_float)0.00000000000000213349,
(c_float)-0.00667074917791549236,
(c_float)-0.00319743745108638355,
(c_float)-0.00319743745108634625,
(c_float)0.00003069570446276794,
(c_float)-0.00000000000000000002,
(c_float)-0.00287399953165270831,
(c_float)0.00000000000000002693,
(c_float)0.00162637732257278926,
(c_float)0.00000000000000011705,
(c_float)-2.69188873564595043675,
(c_float)-0.00000000000000011705,
(c_float)0.00165052262238573320,
(c_float)0.00072747270271719222,
(c_float)0.00072747270271725066,
(c_float)-0.00000266580438163426,
(c_float)0.00000000000000000028,
(c_float)-0.00747234159292235484,
(c_float)0.00000000000000007191,
(c_float)0.00434193145608195892,
(c_float)-0.00000000000000129307,
(c_float)-2.37226521255611588757,
(c_float)0.00000000000000129307,
(c_float)0.00767896616829663505,
(c_float)0.00346146073398334760,
(c_float)0.00346146073398331507,
(c_float)-0.00003459005775076366,
(c_float)0.00000000000000000042,
(c_float)-0.01055266210193920445,
(c_float)0.00000000000000012025,
(c_float)0.00616565746735418807,
(c_float)-0.00000000000000195610,
(c_float)-2.10797845709817410764,
(c_float)0.00000000000000195610,
(c_float)0.01194865658838166998,
(c_float)0.00531323013466991362,
(c_float)0.00531323013466988760,
(c_float)-0.00006409907318016826,
(c_float)0.00000000000000000107,
(c_float)-0.01266033036926470477,
(c_float)0.00000000000000027775,
(c_float)0.00741699337426989305,
(c_float)-0.00000000000000499217,
(c_float)-1.90062575233786668072,
(c_float)0.00000000000000499217,
(c_float)0.01505080450883576094,
(c_float)0.00659201766131710908,
(c_float)0.00659201766131699892,
};
c_float du[10] = {
(c_float)1546230761875331693453892386816.00000000000000000000,
(c_float)1961908084914227009856957579264.00000000000000000000,
(c_float)2470958550782751084310484221952.00000000000000000000,
(c_float)2955025458058649491470370734080.00000000000000000000,
(c_float)3165625847384802836671570640896.00000000000000000000,
(c_float)3013589427797362414509761757184.00000000000000000000,
(c_float)2690262358323378088435892879360.00000000000000000000,
(c_float)2367923281100033869049835290624.00000000000000000000,
(c_float)2101812799630819813159170211840.00000000000000000000,
(c_float)1893208758963596848849534058496.00000000000000000000,
};
c_float dl[10] = {
(c_float)43.73990164506517430709,
(c_float)55.39608584363735133138,
(c_float)69.64540530725773237464,
(c_float)83.14708086102051254329,
(c_float)88.92789399033895847424,
(c_float)84.52594337012639869045,
(c_float)75.34655553862666010900,
(c_float)66.22691069087967719042,
(c_float)58.70753892587585198726,
(c_float)52.81599812306452434996,
};
c_float Uth_offset[22] = {
(c_float)0.00002981555958874968,
(c_float)-0.00027712431861415623,
(c_float)0.39786657330741409533,
(c_float)-0.25677001857163594956,
(c_float)-0.24762295388200894486,
(c_float)1.29402865173813763633,
(c_float)0.24762295388200894486,
(c_float)-1.29402865173813763633,
(c_float)-0.30751482971942800670,
(c_float)0.16033831739504394998,
(c_float)-0.15509981211148127223,
(c_float)0.00002981555958874974,
(c_float)0.00027712431861415623,
(c_float)0.39786657330741548311,
(c_float)0.25677001857163594956,
(c_float)-0.24762295388200791790,
(c_float)-1.29402865173813741428,
(c_float)0.24762295388200791790,
(c_float)1.29402865173813741428,
(c_float)-1.13142864570171020056,
(c_float)-0.15509981211148124447,
(c_float)0.16033831739504403324,
};
c_float u_offset[2] = {
(c_float)52.48523834676298349677,
(c_float)-8.67820443788363427018,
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
c_float MPC_PLANT_DYNAMICS[60] = {
(c_float)-1.68605741934708674989,
(c_float)0.89476858379336143834,
(c_float)0.00000000000000000000,
(c_float)0.00004738338834551584,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)-0.74493360952024945121,
(c_float)-0.74493360952024945121,
(c_float)1.57417009000785323991,
(c_float)-15.05153389413755604664,
(c_float)0.00000000000000000000,
(c_float)0.77806747839190204541,
(c_float)0.00000000000000000000,
(c_float)0.00046091085471292276,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)0.33293875109574350146,
(c_float)-0.33293875109574344595,
(c_float)0.75257669470687771351,
(c_float)65.57134503865560759550,
(c_float)0.00004738338834552434,
(c_float)0.00000000000000000000,
(c_float)0.89480757512627162598,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)-1.11202272552058367694,
(c_float)-1.11202272552058367694,
(c_float)-1.05452180089161262622,
(c_float)9.46048149671451454878,
(c_float)0.00000000000000000000,
(c_float)0.00046091085471298179,
(c_float)0.00000000000000000000,
(c_float)0.77851108245728029011,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)0.52970230939405571480,
(c_float)-0.52970230939405571480,
(c_float)-0.47302407483572572744,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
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
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)1.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
};
c_float MPC_MEASUREMENT_FUNCTION[16] = {
(c_float)30.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)-1.79677351431069243226,
(c_float)0.00000000000000000000,
(c_float)1.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)1.00000000000000000000,
(c_float)28.35555555555555429237,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)-0.30901775888877647258,
(c_float)0.00000000000000000000,
(c_float)1.00000000000000000000,
(c_float)0.08222222222222222432,
};
c_float K_TRANSPOSE_OBSERVER[12] = {
(c_float)-0.00000034712604402604,
(c_float)0.00000000000000000000,
(c_float)-0.03154939881978771621,
(c_float)0.00000000000000000000,
(c_float)0.59238861025194733401,
(c_float)0.00000000000000000000,
(c_float)0.00000000000000000000,
(c_float)0.00000004481237661151,
(c_float)0.00000000000000000000,
(c_float)-0.00588796749927332323,
(c_float)0.00000000000000000000,
(c_float)0.61721999332224830592,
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
