"""Host protocol tests only: no real SDK library is linked or loaded."""
from pathlib import Path
import ctypes
import ast
import sys
import json
import shutil
import subprocess


def _compile(args):
    subprocess.run(args, check=True, capture_output=True, text=True)


def test_private_wrapper_preserves_sdk_abi_and_scopes(tmp_path):
    assert "jittor" not in sys.modules
    root = Path(__file__).resolve().parents[3]
    compiler = shutil.which("g++") or shutil.which("clang++")
    assert compiler
    header = root / "backends/acl/include/ascendc_launch_capture_source.h"
    code = header.read_text().split('R"JT_CAPTURE(', 1)[1].split(')JT_CAPTURE"', 1)[0]
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime/kernel.h").write_text(r'''#pragma once
#include <cstdint>
using rtError_t = int32_t;
using rtStream_t = void*;
struct rtSmDesc_t { uint64_t fixture; };
extern "C" rtError_t rtKernelLaunch(const void*, uint32_t, void*, uint32_t, rtSmDesc_t*, rtStream_t);
''')
    # A named fake dependency with no SDK DT_NEEDED/RPATH. It checks every
    # original argument and returns the requested signed 32-bit status.
    fake = tmp_path / "fake.cc"
    fake.write_text(r'''#include "runtime/kernel.h"
#include <cassert>
#include <atomic>
static std::atomic<unsigned> calls{0};
extern "C" unsigned fake_calls() { return calls.load(); }
extern "C" rtError_t rtKernelLaunch(const void* f,uint32_t b,void* a,uint32_t z,rtSmDesc_t* sm,rtStream_t stream) {
 assert(f == reinterpret_cast<void*>(0x1234)); assert(b == 7);
 assert(z == sizeof(int32_t)); assert(sm && sm->fixture == 987);
 assert(stream == reinterpret_cast<void*>(0x5678));
 ++calls; return *static_cast<int32_t*>(a);
}
''')
    sdk = tmp_path / "libcapture_fixture.so"
    _compile([compiler, "-shared", "-fPIC", "-std=c++14", "-I", str(tmp_path),
              str(fake), "-o", str(sdk)])
    entry = r'''
#include <thread>
#include <stdexcept>
static int32_t call(int32_t status) {
 rtSmDesc_t sm{987};
 return rtKernelLaunch(reinterpret_cast<void*>(0x1234),7,&status,sizeof(status),&sm,reinterpret_cast<void*>(0x5678));
}
extern "C" int32_t run(int mode,int32_t status,uint32_t* count,int32_t* saved,void** stream) {
 JtAscendcCaptureScope scope(count,saved,stream);
 if(mode==0) return status;
 if(mode==3) { std::thread t([&]{call(status);}); t.join(); return status; }
 if(mode==4) {
   uint32_t n; int32_t s; void* p;
   { JtAscendcCaptureScope inner(&n,&s,&p); call(123); }
   if(n!=1 || s!=123 || p!=reinterpret_cast<void*>(0x5678)) return 999;
 }
 if(mode==5) { try { JtAscendcCaptureScope inner(nullptr,nullptr,nullptr); throw std::runtime_error("fixture"); } catch(const std::runtime_error&) {} }
 if(mode==8) {
   uint32_t n; int32_t s; void* p;
   std::thread t([&]{ JtAscendcCaptureScope child(&n,&s,&p); call(456); }); t.join();
   if(n!=1 || s!=456 || p!=reinterpret_cast<void*>(0x5678)) return 999;
 }
 if(mode==6) { call(status); call(status); }
 if(mode==7) { JtAscendcCaptureScope inner(nullptr,nullptr,nullptr); return call(status); }
 int32_t result=call(status);
 if(mode==2) call(status);
 return result;
}
'''
    loaded = []
    for label in ("one", "two"):
        source = tmp_path / (label + ".cc")
        source.write_text(code + entry)
        lib = tmp_path / (label + ".so")
        _compile([compiler, "-std=c++14", "-shared", "-fPIC", "-pthread",
                  "-I", str(tmp_path), str(source), "-L", str(tmp_path),
                  "-lcapture_fixture", "-Wl,--wrap=rtKernelLaunch,--no-undefined",
                  "-Wl,-rpath," + str(tmp_path), "-o", str(lib)])
        dynamic = subprocess.check_output(["readelf", "-d", str(lib)], text=True)
        assert "libcapture_fixture.so" in dynamic
        assert "libruntime.so" not in dynamic and "libascendcl" not in dynamic
        symbols = subprocess.check_output(["nm", "-D", str(lib)], text=True)
        assert "__wrap_rtKernelLaunch" not in symbols
        obj = ctypes.CDLL(str(lib), mode=ctypes.RTLD_LOCAL)
        obj.run.argtypes = [ctypes.c_int, ctypes.c_int32, ctypes.POINTER(ctypes.c_uint32),
                            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_void_p)]
        obj.run.restype = ctypes.c_int32
        loaded.append(obj)
    fake_lib = ctypes.CDLL(str(sdk), mode=ctypes.RTLD_LOCAL)
    fake_lib.fake_calls.restype = ctypes.c_uint
    for obj in loaded:
        for mode, increment, observed in ((0,0,0),(1,1,1),(2,2,2),(3,1,0),
                                          (4,2,1),(5,1,1),(6,3,2),(7,1,0),(8,2,1)):
            for status in (0, 507035, -1, -2147483648, 2147483647):
                before = fake_lib.fake_calls()
                count, saved, stream = ctypes.c_uint32(999), ctypes.c_int32(999), ctypes.c_void_p(999)
                assert obj.run(mode,status,ctypes.byref(count),ctypes.byref(saved),ctypes.byref(stream)) == status
                assert fake_lib.fake_calls() - before == increment
                assert count.value == observed
                assert saved.value == (status if observed else 0)
                assert stream.value == (0x5678 if observed else None)
        before = fake_lib.fake_calls()
        assert obj.run(1,-77,None,None,None) == -77
        assert fake_lib.fake_calls() == before + 1


def test_real_recorder_retains_sdk_failure_and_rejects_complete(tmp_path):
    assert "jittor" not in sys.modules
    root = Path(__file__).resolve().parents[3]
    compiler = shutil.which("g++") or shutil.which("clang++")
    assert compiler
    source = tmp_path / "record.cc"
    source.write_text(r'''
#include "runtime/launch_diagnostics.h"
#include "runtime/device_state.h"
#include "ascendc_launch_capture_source.h"
#include <cstring>
#include <iostream>
namespace jittor {
LaunchHistory& runtime_launch_history() { static auto* h=new LaunchHistory;return *h; }
RuntimeDeviceState& runtime_device_state() { throw std::runtime_error("no device access"); }
const char* backend_name(BackendId id) {return id==BackendId::Cpu?"cpu":"acl";}
const BackendOps& backend_ops(BackendId) {throw std::runtime_error("no backend access");}
BackendRegistry& backend_registry() {throw std::runtime_error("no registry access");}
const BackendOps& BackendRegistry::get(const string&) const {throw std::runtime_error("no lookup");}
}
int main() {
 using namespace jittor;
 LaunchRecord r; std::strcpy(r.name,"synthetic_submission"); r.op_id=7;
 r.origin=runtime_launch_history().intern_origin("submission_fixture.py",12);
 LaunchOperationScope scope(r);
 auto stream=BackendStream{{BackendId::Acl,2},reinterpret_cast<void*>(0x5678)};
 for(int32 code : {0,507035,-1}) {
   auto token=launch_capture_begin("acl",2,2);
   record_sdk_launch_result(stream,code,"rtKernelLaunch");
   std::cout<<launch_capture_end(token)<<'\n';
 }
 auto token=launch_capture_begin("acl",2,1);
 record_sdk_launch_result(stream,0,"rtKernelLaunch");
 record_sdk_launch_result(stream,-2147483647-1,"rtKernelLaunch");
 std::cout<<launch_capture_end(token)<<'\n';
 for(int mode=0;mode<4;++mode) {
   token=launch_capture_begin("acl",2,1);
   auto selected=stream;
   if(mode==3) selected.device.index=-1;
   record_ascendc_launch_result(selected,mode==0?0:(mode==1?2:1),0,
                              mode==2?nullptr:stream.handle);
   std::cout<<launch_capture_end(token)<<'\n';
 }
 // Closed windows cannot retain reports or lend success to the next window.
 record_sdk_launch_result(stream,0,"rtKernelLaunch");
 token=launch_capture_begin("acl",2,1);
 std::cout<<launch_capture_end(token)<<'\n';
}
''')
    binary = tmp_path / "recorder"
    _compile([compiler,"-std=c++14","-pthread","-I",str(root / "src"),"-I",str(root / "backends/acl/include"),str(source),
              str(root / "src/runtime/launch_diagnostics.cc"),"-o",str(binary)])
    run = subprocess.run([str(binary)],check=True,capture_output=True,text=True,timeout=20)
    good, positive, negative, overflow, *remaining = map(json.loads,run.stdout.splitlines())
    gaps, empty = remaining[:4], remaining[4]
    assert good["schema"] == 2 and good["complete"] and good["failed_submissions"] == 0
    for report, code in ((good,0),(positive,507035),(negative,-1)):
        event = report["events"][0]
        assert event["sdk_result"] and event["sdk_status"] == code
        assert event["sdk_api"] == "rtKernelLaunch" and event["stream"] == 0x5678
        assert event["origin"]["file"] == "submission_fixture.py"
        assert report["complete"] == (code == 0)
        assert report["failed_submissions"] == int(code != 0)
    assert overflow["failed_submissions"] == 1 and overflow["dropped"] == 1
    assert not overflow["complete"]
    for gap in gaps:
        assert gap["gaps"] == gap["unobserved_paths"] == 1
        assert not gap["complete"] and gap["events"] == []
    assert empty["complete"] and empty["seen"] == empty["retained"] == 0
    assert empty["events"] == []


def test_launch_capture_report_acceptance_without_core():
    # Compile the unchanged public class AST, not a rewritten consumer. Its
    # only global dependency is json; importing the parent package starts Core.
    root = Path(__file__).resolve().parents[3]
    source = root / "python/jittor/_runtime/introspection.py"
    tree = ast.parse(source.read_text(), filename=str(source))
    tree.body = [node for node in tree.body if isinstance(node, ast.ClassDef)
                 and node.name == "LaunchCapture"]
    assert len(tree.body) == 1
    namespace = {"json": json}
    exec(compile(tree, str(source), "exec"), namespace)
    capture_type = namespace["LaunchCapture"]

    class ReportFixture:
        def __init__(self, report):
            self.report = report
        def launch_capture_begin(self, *args):
            return 41
        def launch_capture_end(self, token):
            assert token == 41
            return json.dumps(self.report)

    def closed(report):
        with capture_type(ReportFixture(report), "acl", 0, 2) as capture:
            pass
        return capture

    for report in ({"complete": True, "retained": 0, "events": []},
                   {"complete": False, "retained": 1, "failed_submissions": 1,
                    "events": [{"sdk_result": True, "sdk_status": 507035}]}):
        capture = closed(report)
        detached = capture.report
        detached.update(complete=True, retained=1, failed_submissions=0)
        detached["events"] = [{"sdk_result": True, "sdk_status": 0}]
        try:
            capture.require_complete()
        except RuntimeError:
            pass
        else:
            raise AssertionError("empty/failed original report was accepted")
        assert capture.report == report
    report = {"complete": True, "retained": 1, "failed_submissions": 0,
              "events": [{"sdk_result": True, "sdk_status": 0}]}
    assert closed(report).require_complete() == report
    assert "jittor" not in sys.modules
