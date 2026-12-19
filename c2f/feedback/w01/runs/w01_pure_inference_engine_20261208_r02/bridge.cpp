#include "w01_inference_timing.hpp"
#include "w01_history.hpp"
// Frozen contact implementation; additions below only observe state and correction work.
#define dependent_contact_step_ frozen_step_
#define dependent_contact_apply_ frozen_apply_
#define dependent_contact_audit_ frozen_audit_
#include "frozen/nurbs_gpts_bridge.cpp"
#undef dependent_contact_step_
#undef dependent_contact_apply_
#undef dependent_contact_audit_
#include <array>
namespace panel {
bool initialized=false,pure=false;std::vector<int> ids,selected,fixed,impactor;
std::vector<std::array<int,4>> quads;
std::vector<double> initial,previous,correction,area0;
std::ofstream states,summary;double next=0,work=0,minratio=1,maxfixed=0,lasttime=0;
double area(const std::array<int,4>&q,const double*x){double a=0;for(int j=0;j<4;j++){int i=q[j],k=q[(j+1)%4];a+=x[3*i]*x[3*k+1]-x[3*k]*x[3*i+1];}return a*.5;}
void init(int n,const int*ex,const double*x,const double*m){
 w01_history::contact.configure();
 ids.assign(ex,ex+n);initial.assign(x,x+3*n);previous=initial;correction.assign(3*n,0);
 pure=bool(std::ifstream("pure_compute.on"));std::unordered_map<int,int> map;for(int i=0;i<n;i++)map[ex[i]]=i;
 std::ifstream in("panel_observer.dat");if(!in)ocb::fail("Missing panel observer configuration");
 auto group=[&](std::vector<int>&out){int count,k;in>>count;for(int j=0;j<count;j++){in>>k;if(!map.count(k))ocb::fail("Observer ID absent");out.push_back(map[k]);}};
 group(selected);group(fixed);group(impactor);int ne;in>>ne;
 for(int j=0;j<ne;j++){std::array<int,4> q;for(auto &k:q){int e;in>>e;k=map.at(e);}quads.push_back(q);area0.push_back(area(q,x));if(area0.back()<=0)ocb::fail("Initial element orientation");}
 if(!in)ocb::fail("Incomplete panel observer configuration");
 std::ofstream out("node_mapping.csv");out<<std::setprecision(17)<<"external_id,internal_id,mass,x,y\n";
 for(int i=0;i<n;i++)out<<ex[i]<<','<<i+1<<','<<m[i]<<','<<x[3*i]<<','<<x[3*i+1]<<'\n';
 if(!pure&&!w01_inference::quiet){states.open("selected_states.bin",std::ios::binary);summary.open("panel_history.csv");summary<<std::setprecision(17)<<"cycle,time_s,dt1,dt2,support_x,support_y,correction_x,correction_y,correction_work_j,px,py,impactor_vx,impactor_vy,min_area_ratio,max_fixed_displacement\n";}
 initialized=true;
}
}
extern "C" void dependent_contact_step_(int*n,int*cy,double*t,double*dt1,double*dt2,double*x,double*v,double*m,int*ids,int*np,int*nt){
 if(!panel::initialized)panel::init(*n,ids,x,m);
 frozen_step_(n,cy,t,dt1,dt2,x,v,m,ids,np,nt);
}
extern "C" void dependent_contact_apply_(int*n,int*cy,double*x,double*a){frozen_apply_(n,cy,x,a);}
extern "C" void dependent_contact_audit_(int*n,int*cy,double*t,double*dt1,double*dt2,double*x,double*v,double*m,double*a){if(!panel::pure)frozen_audit_(n,cy,t,dt1,dt2,x,v,m,a);}
extern "C" void __real_correct_(int*,int*,double*,double*,double*,double*,double*,double*,double*,double*);
extern "C" void __wrap_correct_(int*n,int*cy,double*t,double*dt2,double*dt1,double*x,double*d,double*v,double*m,double*a){
 using namespace panel;if(!initialized)ocb::fail("Observer hook order");
 if(pure){__real_correct_(n,cy,t,dt2,dt1,x,d,v,m,a);return;}
 if(w01_inference::quiet){
  std::array<double,1017> before;
  std::copy_n(a,3*(*n),before.begin());
  __real_correct_(n,cy,t,dt2,dt1,x,d,v,m,a);
  for(int i:fixed){
   maxfixed=std::max(maxfixed,std::hypot(x[3*i]-initial[3*i],x[3*i+1]-initial[3*i+1]));
   if(std::abs(a[3*i]-before[3*i])+std::abs(a[3*i+1]-before[3*i+1])>1e-10)
    ocb::fail("Correction applied to constrained node");
  }
  for(size_t j=0;j<quads.size();j++)minratio=std::min(minratio,area(quads[j],x)/area0[j]);
  if(minratio<=0 || maxfixed>1e-10)ocb::fail("Invalid element or fixed boundary motion");
  return;
 }
 for(int i=0;i<3*(*n);i++){work+=correction[i]*(x[i]-previous[i]);}
 previous.assign(x,x+3*(*n));
 std::vector<double> before(a,a+3*(*n));__real_correct_(n,cy,t,dt2,dt1,x,d,v,m,a);
 double cx=0,cyy=0,rx=0,ry=0,px=0,py=0,ivx=0,ivy=0,im=0;
 for(int i=0;i<3*(*n);i++)correction[i]=a[i]-before[i];
 for(int i=0;i<*n;i++){cx+=correction[3*i];cyy+=correction[3*i+1];px+=m[i]*v[3*i];py+=m[i]*v[3*i+1];}
 for(int i:fixed){rx-=a[3*i];ry-=a[3*i+1];maxfixed=std::max(maxfixed,std::hypot(x[3*i]-initial[3*i],x[3*i+1]-initial[3*i+1]));if(std::abs(correction[3*i])+std::abs(correction[3*i+1])>1e-10)ocb::fail("Correction applied to constrained node");}
 for(int i:impactor){im+=m[i];ivx+=m[i]*v[3*i];ivy+=m[i]*v[3*i+1];}
 for(size_t j=0;j<quads.size();j++)minratio=std::min(minratio,area(quads[j],x)/area0[j]);
 if(minratio<=0 || maxfixed>1e-10)ocb::fail("Invalid element or fixed boundary motion");
 if(w01_history::stride){
  auto& history=w01_history::contact;
  history.min_area_ratio=minratio;history.max_fixed_displacement=maxfixed;
  history.cumulative_correction_work=work;
 }
 if(w01_history::due(*cy)) summary<<*cy<<','<<*t<<','<<*dt1<<','<<*dt2<<','<<rx<<','<<ry<<','<<cx<<','<<cyy<<','<<work<<','<<px<<','<<py<<','<<ivx/im<<','<<ivy/im<<','<<minratio<<','<<maxfixed<<'\n';
 if(w01_history::stride ? w01_history::due(*cy) : *t+1e-14>=next){std::vector<double> row{*t};for(int i:selected){row.push_back(x[3*i]);row.push_back(x[3*i+1]);row.push_back(v[3*i]);row.push_back(v[3*i+1]);}states.write(reinterpret_cast<char*>(row.data()),row.size()*sizeof(double));next=*t+1e-6;}
 if(!w01_history::stride && *cy%100==0){states.flush();summary.flush();}lasttime=*t;
}

extern "C" void w01_inference_prepare_force_(int*);
extern "C" int w01_inference_print_allowed_(){
 return w01_inference::quiet ? 0 : 1;
}
extern "C" void w01_inference_begin_(int* n,int* cycle,double* time,double* x,double* mass,
                                    int* ids,int* domains,int* threads,int* sensors,int* timed){
 *timed=0;
 try {
  if(!w01_inference::configure(*n,*cycle,*time,*domains,*threads,*sensors)) return;
  panel::init(*n,ids,x,mass);
  w01_prepare_contact(n,time,x,mass,ids,domains,threads);
  if(!ocb::active || !ocb::engine) throw std::runtime_error("W01 contact initialization is required");
  w01_inference_prepare_force_(n);
  *timed=w01_inference::planned;
  w01_inference::started=w01_inference::Clock::now();
 } catch(const std::exception& error){ocb::fail(error.what());}
}
extern "C" void w01_inference_end_(int* n,int* cycle,double* time,double* x,double* v){
 try {
  w01_inference::min_area_ratio=panel::minratio;
  w01_inference::max_fixed_displacement=panel::maxfixed;
  w01_inference::finish(*n,*cycle,*time,x,v);
 } catch(const std::exception& error){ocb::fail(error.what());}
}
extern "C" void __real_dump_dtnoda_pick_(int*,double*,int*,int*,int*,int*,int*,double*,double*,
    double*,double*,double*,double*,double*,int*,int*,int*);
extern "C" void __wrap_dump_dtnoda_pick_(int* cycle,double* time,int* branch,int* first,int* last,
    int* node,int* id,double* pick,double* dt,double* mass,double* stiff,double* nodal,
    double* minimum,double* factor,int* i_minimum,int* element,int* element_type){
 if(!w01_inference::quiet)
  __real_dump_dtnoda_pick_(cycle,time,branch,first,last,node,id,pick,dt,mass,stiff,nodal,
                         minimum,factor,i_minimum,element,element_type);
}
