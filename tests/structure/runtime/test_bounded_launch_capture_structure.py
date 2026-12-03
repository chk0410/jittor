"""Compile the real recorder; synthetic CPU records test storage, not hardware."""
from pathlib import Path
import json
import shutil
import subprocess


def test_native_capture_lifecycle_threads_and_loss(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    assert compiler, "native capture regression requires a host C++ compiler"
    root = Path(__file__).resolve().parents[3]
    source = tmp_path / "capture.cc"
    source.write_text(r'''
#include "runtime/launch_diagnostics.h"
#include "runtime/device_state.h"
#include <cassert>
#include <cstring>
#include <iostream>
#include <thread>
namespace jittor {
LaunchHistory& runtime_launch_history() { static auto* h = new LaunchHistory; return *h; }
RuntimeDeviceState& runtime_device_state() { throw std::runtime_error("unexpected device access"); }
const char* backend_name(BackendId id) { return id == BackendId::Cpu ? "cpu" : "acl"; }
const BackendOps& backend_ops(BackendId) { throw std::runtime_error("unexpected backend access"); }
BackendRegistry& backend_registry() { throw std::runtime_error("unexpected registry access"); }
const BackendOps& BackendRegistry::get(const string&) const { throw std::runtime_error("unexpected lookup"); }
}
template<class F> void rejected(F f) { bool did=false; try { f(); } catch(const jittor::UserError&) { did=true; } assert(did); }
int main() {
 using namespace jittor;
 LaunchRecord record;
 std::strcpy(record.name, "synthetic_cpu_fixture"); record.op_id=9;
 record.origin=runtime_launch_history().intern_origin("fixture.py", 10);
 assert(!launch_capture_enabled());
 for (int i=0;i<4;++i) rejected([&] { launch_capture_begin(i==0?"cuda":"cpu", i==1?-1:0, i==2?0:(i==3?65537:8)); });
 auto token=launch_capture_begin("cpu",0,200);
 rejected([&] {launch_capture_begin("cpu",0,200);});
 { LaunchOperationScope scope(record);
   // Old pre-dispatch candidates must never enter the new capture.
   for(int i=0;i<100;++i) record_active_launch({{BackendId::Cpu,0},nullptr});
 }
 std::thread wrong([&] {rejected([&] {launch_capture_end(token);});}); wrong.join();
 auto worker=[&] {
   LaunchOperationScope scope(record);
   for(int i=0;i<70;++i) record_successful_launch({{BackendId::Cpu,0},nullptr});
 };
 std::thread a(worker),b(worker);a.join();b.join();
 std::cout << launch_capture_end(token) << '\n';
 assert(!launch_capture_enabled());
 rejected([&] {launch_capture_end(token);});
 auto next=launch_capture_begin("cpu",0,2);
 rejected([&] {launch_capture_end(token);});
 { LaunchOperationScope scope(record); for(int i=0;i<5;++i) record_successful_launch({{BackendId::Cpu,0},nullptr}); }
 std::cout << launch_capture_end(next) << '\n';
 next=launch_capture_begin("cpu",0,2);
 { LaunchRecord unknown; LaunchOperationScope scope(unknown); record_successful_launch({{BackendId::Cpu,0},nullptr}); }
 std::cout << launch_capture_end(next) << '\n';
 next=launch_capture_begin("cpu",0,2);
 { auto r=record; r.origin=runtime_launch_history().intern_origin(string(500,'x').c_str(), 11);
   LaunchCaptureMembers members; members.count=65; r.fused_count=65;
   for(int i=0;i<64;++i) {members.ids[i]=i+1;members.origins[i]=record.origin;}
   LaunchOperationScope scope(r,&members); record_successful_launch({{BackendId::Cpu,0},nullptr}); }
 std::cout << launch_capture_end(next) << '\n';
 next=launch_capture_begin("cpu",0,2);
 note_launch_capture_gap(BackendId::Acl,"device_query_failed"); // unrelated backend ignored
 note_launch_capture_gap(BackendId::Cpu,"device_query_failed");
 note_launch_capture_gap(BackendId::Cpu,"unobserved");
 std::cout << launch_capture_end(next) << '\n';
 next=launch_capture_begin("acl",3,2);
 { LaunchOperationScope scope(record); record_successful_launch({{BackendId::Cpu,0},nullptr}); }
 std::cout << launch_capture_end(next) << '\n'; // no invented ACL event
}
''')
    binary = tmp_path / "capture"
    subprocess.run([compiler, "-std=c++14", "-pthread", "-I", str(root / "src"),
                    str(source), str(root / "src/runtime/launch_diagnostics.cc"),
                    "-o", str(binary)], check=True, capture_output=True, text=True)
    run = subprocess.run([str(binary)], check=True, timeout=20, capture_output=True, text=True)
    good, overflow, unknown, truncated, gaps, filtered = map(json.loads, run.stdout.splitlines())
    assert good["complete"] and good["retained"] == good["seen"] == 140
    assert len({e["thread"] for e in good["events"]}) == 2
    seqs = [e["seq"] for e in good["events"]]
    assert seqs == sorted(set(seqs)) and min(seqs) > good["start_seq"]
    assert all(e["origin"]["file"] == "fixture.py" for e in good["events"])
    assert not overflow["complete"] and overflow["dropped"] == 3 and overflow["retained"] == 2
    assert overflow["start_seq"] == good["end_seq"]
    assert not unknown["complete"] and not unknown["metadata_complete"]
    assert not truncated["complete"] and truncated["events"][0]["fused_truncated"]
    assert len(truncated["events"][0]["fused_members"]) == 64
    assert truncated["events"][0]["origin"]["truncated"]
    assert gaps["gaps"] == 2 and gaps["device_query_failures"] == 1 and gaps["unobserved_paths"] == 1
    assert not gaps["complete"]
    assert filtered["seen"] == 0 and filtered["events"] == []
