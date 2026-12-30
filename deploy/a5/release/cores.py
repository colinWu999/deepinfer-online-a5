import sys,os,re,shutil,subprocess
import torch, torch_npu
hint=os.getenv('DI_AI_CORES','auto')
n=torch.npu.device_count()
if n!=8:raise SystemExit(f'Expected 8 visible NPUs, got {n}')
values=[]
for i in range(n):
    prop=torch.npu.get_device_properties(i)
    name=torch.npu.get_device_name(i)
    cores=getattr(prop,'cube_core_num',None)
    if not cores and shutil.which("npu-smi"):
        s=subprocess.run(["npu-smi","info","-t","board","-i",str(i)],capture_output=True,text=True,timeout=10).stdout
        found=re.search(r'AI\s*Core\s*(?:Count|Num(?:ber)?)?\s*:\s*(\d+)',s,re.I)
        if found:cores=int(found.group(1))
        elif '9572' in s:cores=28
        elif '9582' in s:cores=32
    if not cores:cores=hint
    values.append(str(cores))
    print('NPU',i,name,'cores',cores,file=sys.stderr)
if len(set(values))!=1 or values[0] not in ('28','32') or hint not in ('auto',values[0]):
    raise SystemExit('Inconsistent or unknown AI core count. Check npu-smi and --ai-cores.')
print(values[0])
