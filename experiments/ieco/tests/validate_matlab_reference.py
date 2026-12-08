"""Compare every proposal/score with the unmodified author MATLAB code on shared random tapes.

Requires a local author source directory containing IECO.m, IECO_sub.m, and
initializationLogistic.m. The source is read-only; temporary RNG shims are isolated.
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch
import numpy as np
from scipy.io import loadmat, savemat
from ..optimizers.ieco import run


class Tape:
    def __init__(self, uniform, normal):
        self.uniform, self.normals = uniform, normal
        self.ui = self.ni = 0
        self.bit_generator = self

    @property
    def state(self):
        return {'ui':self.ui, 'ni':self.ni}

    @state.setter
    def state(self,value):
        self.ui, self.ni = value['ui'], value['ni']

    def random(self,size=None):
        count = 1 if size is None else int(np.prod(size))
        value = self.uniform[self.ui:self.ui+count]; self.ui += count
        return float(value[0]) if size is None else value.reshape(size)

    def normal(self,size=None):
        count = 1 if size is None else int(np.prod(size))
        value = self.normals[self.ni:self.ni+count]; self.ni += count
        return float(value[0]) if size is None else value.reshape(size)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--author-source',type=Path,required=True)
    p.add_argument('--matlab',default='/Applications/MATLAB_R2024b.app/bin/matlab')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    rng=np.random.default_rng(12345)
    u,n=rng.random(50000),rng.normal(size=50000)
    tape=Tape(u,n); trace=[]
    def objective(x):
        value=float(np.sum((x-np.array([.23,.51,.73]))**2))
        trace.append(np.r_[x,value]); return value
    with patch('experiments.ieco.optimizers.ieco.np.random.default_rng',return_value=tape):
        result=run(objective,3,population=6,iterations=9,seed=0)
    with tempfile.TemporaryDirectory(prefix='ieco_reference_') as temp:
        root=Path(temp)
        savemat(root/'tapes.mat',{'IECO_U':u,'IECO_N':n})
        for name,arr,counter in [('rand','IECO_U','IECO_UI'),('randn','IECO_N','IECO_NI')]:
            (root/f'{name}.m').write_text(f'''function y={name}(varargin)
global {arr} {counter};
dims=[varargin{{:}}];
if isempty(dims), dims=[1 1]; elseif isscalar(dims), dims=[dims dims]; end
count=prod(dims);
y=reshape({arr}({counter}+(1:count)),dims);
{counter}={counter}+count;
end
''')
        (root/'ieco_fixture_objective.m').write_text('''function v=ieco_fixture_objective(x)
global IECO_TRACE;
v=sum((x-[.23 .51 .73]).^2);
IECO_TRACE(end+1,:)=[x v];
end
''')
        quote=lambda path: str(path).replace("'","''")
        script=f'''warning('off','MATLAB:dispatcher:nameConflict');
addpath('{quote(args.author_source.resolve())}');
global IECO_U IECO_N IECO_UI IECO_NI IECO_TRACE;
load('{quote(root/'tapes.mat')}');
IECO_UI=0; IECO_NI=0; IECO_TRACE=zeros(0,4);
addpath('{quote(root)}','-begin');
[best,position,curve]=IECO(6,9,0,1,3,@ieco_fixture_objective);
save('{quote(root/'result.mat')}','best','position','curve','IECO_TRACE','IECO_UI','IECO_NI');
'''
        (root/'verify.m').write_text(script)
        proc=subprocess.run([args.matlab,'-batch',f"run('{quote(root/'verify.m')}')"],
                            capture_output=True,text=True,timeout=180)
        if proc.returncode:
            raise RuntimeError(proc.stdout+'\n'+proc.stderr)
        matlab=loadmat(root/'result.mat',squeeze_me=True)
        np.testing.assert_allclose(np.array(trace),matlab['IECO_TRACE'],rtol=1e-10,atol=1e-12)
        np.testing.assert_allclose(result['overall_score'],matlab['best'],rtol=1e-10,atol=1e-12)
        np.testing.assert_allclose(result['overall_position'],matlab['position'],rtol=1e-10,atol=1e-12)
        assert tape.ui==matlab['IECO_UI'] and tape.ni==matlab['IECO_NI']
        report={'passed':True,'objective_calls':len(trace),'uniform_draws':tape.ui,'normal_draws':tape.ni,
                'max_absolute_trace_error':float(np.max(np.abs(np.array(trace)-matlab['IECO_TRACE']))),
                'scope':'All proposals and fitnesses, 6 candidates, 9 iterations, both restart phases; shared random tapes.',
                'author_source':str(args.author_source.resolve())}
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
