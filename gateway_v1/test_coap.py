"""Python 3.4+ CLI: python3 test_coap.py IPv6 ON --id cmd-001 [--seq N]

Protocol 3 payload is "seq,command_id,ON|OFF". Without --seq, seq is this
machine's wall-clock milliseconds mod 2**32, so it is newer than what an
earlier run sent. If the node answers 4.12 (stale), it has already applied a
newer seq, e.g. from a host whose clock is ahead of this VM.
"""
import argparse
import json
import time
import uuid
from gateway import coap_put, coap_get, validate_command_id, validate_seq

def main():
    p=argparse.ArgumentParser()
    p.add_argument('address')
    p.add_argument('action',choices=('ON','OFF','GET'))
    p.add_argument('--id',default=None)
    p.add_argument('--seq',type=int,default=None)
    p.add_argument('--timeout',type=float,default=10.)
    args=p.parse_args()
    if not 0<args.timeout<=60:
        p.error('timeout must be >0 and <=60 seconds')
    if args.action=='GET':
        result=coap_get(args.address,timeout=args.timeout)
        print(json.dumps(result,indent=2))
        return 0 if result.get('online') else 1
    cid=args.id or uuid.uuid4().hex
    seq=args.seq if args.seq is not None else int(time.time()*1000)%(1<<32)
    try:
        validate_command_id(cid)
        validate_seq(seq)
    except ValueError as exc:p.error(str(exc))
    print('PUT /actuator payload={0},{1},{2}'.format(seq,cid,args.action))
    result=coap_put(args.address,args.action,cid,seq,timeout=args.timeout)
    print(json.dumps(result,indent=2))
    return 0 if result.get('executed') is True else 1
if __name__=='__main__':raise SystemExit(main())
