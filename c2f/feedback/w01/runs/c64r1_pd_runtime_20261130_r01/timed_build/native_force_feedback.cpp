// Isolated native-cell CORRECT: force only, no interpolation or state overwrite.
#include <algorithm>
#include <chrono>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
namespace {
template<class T> T read(std::istream& s) {T v{};if(!s.read(reinterpret_cast<char*>(&v),sizeof(v)))throw std::runtime_error("Truncated force input");return v;}
template<class T> void write(std::ostream& s,T v){s.write(reinterpret_cast<const char*>(&v),sizeof(v));}
void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
bool exists(const char* p){return bool(std::ifstream(p,std::ios::binary));}
struct Dof{int ext,n,axis,role;double mass;};
#include "timing.hpp"
#include "force_cadence.hpp"
#include "feedback_cadence_generated.hpp"
#include "gp_feedback_c64r1_generated.hpp"
#include "autonomous_gp_c64r1_generated.hpp"
class Replay {
 bool checked_=false,active_=false;int total_=0;std::int64_t frames_=0,count_=0;
 std::ifstream input_;std::ofstream actual_;
 Feedback feedback_;
 GpFeedback gp_feedback_;
 bool use_gp_ = false, use_autonomous_ = false;
 NominalGp nominal_gp_;
 ForceCadence cadence_;
 std::vector<Dof> dofs_;std::vector<double> force_,before_,delta_;std::vector<bool> selected_;
 double max_error_=0,max_locked_=0,max_clock_=0,first_t_=0,last_t_=0;
 void summary(){
  if(!active_)return;
  auto tail=actual_.tellp();actual_.seekp(16);write<std::int64_t>(actual_,count_);actual_.seekp(tail);actual_.flush();
  std::ofstream out("w01_native_force_audit.json");
  out<<std::setprecision(17)<<"{\n  \"schema\": \"w01-native-force-runtime-v2\",\n"
   <<"  \"applied_cells\": "<<count_<<",\n  \"table_cells\": "<<frames_
   <<",\n  \"active_dofs\": "<<dofs_.size()<<",\n  \"total_nodes\": "<<total_
   <<",\n  \"first_time_s\": "<<first_t_<<",\n  \"last_time_s\": "<<last_t_
   <<",\n  \"max_active_addition_roundoff_n\": "<<max_error_
   <<",\n  \"max_nonactive_change_n\": "<<max_locked_
   <<",\n  \"max_clock_difference_s\": "<<max_clock_
   <<",\n  \"nominal_source\": \""<<(use_autonomous_?"gp_prediction":"force_table")<<"\","
   <<"\n  \"state_feedback_model\": "<<(use_gp_?"true":"false")
   <<",\n  \"mapping_and_mass_checked\": true,\n  \"all_native_components_checked\": true\n}\n";
  require(bool(out)&&bool(actual_),"Cannot write native force receipt");
 }
 void initialize(int n){
  checked_=true;active_=exists("w01_native_force_mode.on");
  use_autonomous_=exists("w01_autonomous_gp.on");
  require(!use_autonomous_ || active_,"W01 autonomous GP requires native force mode");
  require(use_autonomous_ || !exists("w01_nominal_gp.bin"),"W01 nominal GP file requires autonomous mode");
  require(!exists("force_correct_mode.on")&&!exists("force_probe_mode.on"),"Native-cell Engine rejects legacy correction/probe markers");
  if(!active_){
   require(!exists("w01_feedback.cfg"),"W01 feedback requires native force mode");
   return;
  }
  require(!exists("w01_probe_mode.on"),"Force-only replay cannot overwrite target state");
  require(!exists("w01_native_applied.bin"),"Refusing to overwrite actual-force trace");
  if(use_autonomous_){
   require(!exists("correction_native.bin")&&!exists("w01_target_native.bin"),
           "W01 autonomous GP lane cannot include a true force table or fine target");
  }
  input_.open(use_autonomous_ ? "w01_nominal_gp.bin" : "correction_native.bin",std::ios::binary);
  const std::array<char,8> expected = use_autonomous_
      ? std::array<char,8>{{'W','0','1','N','G','P','1',0}}
      : std::array<char,8>{{'W','0','1','N','C','F','2',0}};
  std::array<char,8> magic{};
  require(bool(input_.read(magic.data(),8))&&magic==expected,"Invalid native-cell force magic");
  total_=read<std::int32_t>(input_);int k=read<std::int32_t>(input_);frames_=read<std::int64_t>(input_);
  require(total_==n&&n==339&&k==129&&frames_>0,"Native force header is not C64R1");
  std::vector<int> ext(n);std::vector<double> mass(n);std::ifstream map("node_mapping.csv");std::string line;std::getline(map,line);std::set<int> present;
  while(std::getline(map,line)){
   std::replace(line.begin(),line.end(),',',' ');std::istringstream row(line);int e,j;double m,x,y;
   require(bool(row>>e>>j>>m>>x>>y)&&j>0&&j<=n,"Invalid native node mapping");
   require(present.insert(j).second,"Repeated native node mapping");ext[j-1]=e;mass[j-1]=m;
  }
  require(present.size()==static_cast<std::size_t>(n),"Incomplete native node mapping");
  selected_.assign(3*n,false);int free=0,hub=0;
  for(int i=0;i<k;++i){
   Dof d{read<std::int32_t>(input_),read<std::int32_t>(input_)-1,read<std::int32_t>(input_),read<std::int32_t>(input_),read<double>(input_)};
   require(d.n>=0&&d.n<n&&d.axis>=0&&d.axis<2&&ext[d.n]==d.ext,"Force DOF mapping mismatch");
   require((d.role==1&&d.ext>=65&&d.ext<=128)||(d.role==3&&d.ext==129&&d.axis==1),"Correction does not match a C64R1 outer axis or hub Y");
   require(!selected_[3*d.n+d.axis],"Repeated correction DOF");selected_[3*d.n+d.axis]=true;
   require(std::isfinite(d.mass)&&d.mass>0&&std::abs(mass[d.n]-d.mass)<=1e-12*std::max(1e-6,d.mass),"Correction mass mapping mismatch");
   free+=d.role==1;hub+=d.role==3;dofs_.push_back(d);
  }
  require(free==128&&hub==1,"C64R1 correction mask mismatch");
  use_gp_ = exists("w01_gp_model.bin");
  require(!exists("w01_target_native.bin"),"C64R1 replay cannot stage a fine target");
  require(!use_gp_||use_autonomous_,"C64R1 affine model requires the nominal GP carrier");
  if(use_autonomous_){
   frames_=nominal_gp_.initialize(input_,frames_,dofs_,use_gp_);
   input_.close();
  }
  if(use_gp_){
   require(!exists("w01_target_native.bin"),"W01 GP lane must not include a fine target");
   gp_feedback_.initialize(dofs_);
  }
  if(!use_autonomous_) cadence_.initialize(dofs_.size(),frames_);
  force_.resize(k);delta_.resize(k);before_.resize(3*n);
  actual_.open("w01_native_applied.bin",std::ios::binary);const char outmagic[8]={'W','0','1','A','P','P','2',0};actual_.write(outmagic,8);
  write<std::int32_t>(actual_,total_);write<std::int32_t>(actual_,k);write<std::int64_t>(actual_,0);
  for(const auto& d:dofs_){write<std::int32_t>(actual_,d.ext);write<std::int32_t>(actual_,d.n+1);write<std::int32_t>(actual_,d.axis);write<std::int32_t>(actual_,d.role);write(actual_,d.mass);}
  require(bool(actual_),"Cannot create actual-force trace");
 }
public:
 ~Replay(){if(active_){try{
  const auto start=Clock::now();
  summary();
  timing.final_flush_ns = elapsed_ns(start, Clock::now());
  timing.write_receipt();
  }catch(...){}}}
 void apply(int n,int cycle,double t,double dt1,double dt2,const double* x,const double* v,const double* mass,double* a){
  if(!checked_){
   const auto start = Clock::now();
   initialize(n);
   timing.init_ns += elapsed_ns(start, Clock::now());
  }
  if(!active_)return;
  require(n==total_&&cycle==count_&&count_<frames_,"Native force cycle sequence mismatch");
  if(use_autonomous_){
   const auto nominal = Clock::now();
   max_clock_=std::max(max_clock_,nominal_gp_.apply(cycle,t,dt1,dt2,dofs_,force_));
   timing.nominal_ns += elapsed_ns(nominal, Clock::now());
   if(use_gp_) gp_feedback_.adjust(cycle,t,dt1,dt2,x,v,dofs_,force_,{cycle%2==0,1.0});
  }else{
   const auto cy=read<std::int32_t>(input_);const double ts=read<double>(input_),d1=read<double>(input_),d2=read<double>(input_);
   require(std::isfinite(ts)&&std::isfinite(d1)&&std::isfinite(d2),"Nonfinite force clock");
   const double clock=std::max({std::abs(ts-t),std::abs(d1-dt1),std::abs(d2-dt2)});
   require(cy==cycle&&std::isfinite(clock)&&clock<=1e-14&&dt2>0&&dt1>=0,"Native force clock mismatch");max_clock_=std::max(max_clock_,clock);
   require(bool(input_.read(reinterpret_cast<char*>(force_.data()),8*force_.size())),"Truncated native force frame");
   const auto action = cadence_.adjust(input_,cycle,t,dt1,dt2,force_);
   if(use_gp_) gp_feedback_.adjust(cycle,t,dt1,dt2,x,v,dofs_,force_,action);
   else feedback_.adjust(cycle,t,dt1,dt2,x,v,dofs_,force_,action);
  }
  const auto checking = Clock::now();
  std::copy(a,a+3*n,before_.begin());
  for(std::size_t i=0;i<dofs_.size();++i){
   const auto& d=dofs_[i];const int j=3*d.n+d.axis;require(std::isfinite(force_[i])&&std::isfinite(a[j]),"Nonfinite native force");
   require(std::abs(mass[d.n]-d.mass)<=1e-12*std::max(1e-6,d.mass),"Native active mass changed");
   a[j]+=force_[i];delta_[i]=a[j]-before_[j];max_error_=std::max(max_error_,std::abs(delta_[i]-force_[i]));
   require(std::abs(delta_[i]-force_[i])<=32*std::numeric_limits<double>::epsilon()*std::max({1.0,std::abs(before_[j]),std::abs(force_[i])}),"Unexpected force addition error");
  }
  for(int j=0;j<3*n;++j)if(!selected_[j]){const double change=std::abs(a[j]-before_[j]);max_locked_=std::max(max_locked_,change);require(change==0,"Nonactive native component changed");}
  const auto writing = Clock::now();
  timing.apply_audit_ns += elapsed_ns(checking, writing);
  write<std::int32_t>(actual_,cycle);write(actual_,t);write(actual_,dt1);write(actual_,dt2);actual_.write(reinterpret_cast<const char*>(delta_.data()),8*delta_.size());require(bool(actual_),"Cannot append actual-force trace");
  if(count_==0)first_t_=t;
  last_t_=t;++count_;if(count_%4096==0)summary();
  timing.trace_ns += elapsed_ns(writing, Clock::now());
 }
};
Replay replay;
}
extern "C" void correct_(int*n,int*cycle,double*t,double*dt2,double*dt1,double*x,double*,double*v,double*mass,double*a){
 try{
  const auto begin = Clock::now();
  replay.apply(*n,*cycle,*t,*dt1,*dt2,x,v,mass,a);
  timing.hook_ns += elapsed_ns(begin, Clock::now());
  ++timing.calls;
 }
 catch(const std::exception& e){std::ofstream("w01_native_force_error.txt")<<e.what()<<'\n';std::cerr<<"W01 native force: "<<e.what()<<'\n';std::exit(89);}
}
