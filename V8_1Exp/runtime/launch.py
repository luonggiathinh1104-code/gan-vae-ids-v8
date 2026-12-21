"""Audited R74 entry: bounded routing, session guards, source protection."""
from pathlib import Path
import argparse,runpy,sys
def main():
 p=argparse.ArgumentParser(add_help=False)
 p.add_argument('--policy',default='bounded_routed');p.add_argument('--session-mode',default='guard')
 for flag in ['fixed','reference-lifecycle','robust-reference','selective-union']:p.add_argument('--'+flag,action='store_true')
 a,_=p.parse_known_args()
 if a.policy!='bounded_routed' or a.session_mode!='guard' or any(getattr(a,k) for k in ['fixed','reference_lifecycle','robust_reference','selective_union']):
  raise SystemExit('Current R74 release supports adaptive bounded_routed + guard only. Use the versioned research runtime for unaudited experiments.')
 if '--early-probe-policy' not in sys.argv:sys.argv.extend(['--early-probe-policy','event'])
 for flag in ['--early-session-alerts','--preserve-unverified-source-alerts']:
  if flag not in sys.argv:sys.argv.append(flag)
 folder=Path(__file__).resolve().parent;sys.path.insert(0,str(folder.parent))
 runpy.run_path(str(folder/'run.py'),run_name='__main__')
if __name__=='__main__':main()
