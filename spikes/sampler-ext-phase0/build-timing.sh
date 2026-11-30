set -e
cd "$(dirname "$0")"
T(){ local s=$(date +%s.%N); "$@" >/dev/null 2>&1; echo "$(echo "$(date +%s.%N) - $s" | bc)"; }
echo "plain (threads, object cached): $(T make -C bs -j16 STAN_THREADS=true $PWD/plain/m_model.so)"
echo "adhessian first model (incl. bridgestan_threads_adhessian.o): $(T make -C bs -j16 STAN_THREADS=true BRIDGESTAN_AD_HESSIAN=true $PWD/ad/m_model.so)"
echo "adhessian second model: $(T make -C bs -j16 STAN_THREADS=true BRIDGESTAN_AD_HESSIAN=true $PWD/ad2/m_model.so)"
ls -la plain/*.so ad/*.so ad2/*.so
