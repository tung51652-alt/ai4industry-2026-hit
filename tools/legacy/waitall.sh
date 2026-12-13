D=/tmp/claude-1000/-home-trantung-LearnAI-AI4Industry-Hackathon/0333e853-9bc7-493b-899c-82578d99b71c/scratchpad/kg; P=/home/trantung/LearnAI/AI4Industry_Hackathon
cd $D || exit 1
sv(){ timeout 150 ./venv/bin/python -u kx.py n5.py 130 > $D/pull.out
 grep '^@@J' pull.out | cut -f2- > j.tmp; [ $(wc -l < j.tmp) -ge 101 ] && cp j.tmp $P/ocr/book_cat_nho.jsonl
 grep '^@@B' pull.out | sed 's/^@@B//' > b.tmp; [ -s b.tmp ] && cp b.tmp $P/eval/ket_qua/bench_full.tsv
 grep '^@@V' pull.out | cut -f2- > v.tmp; [ -s v.tmp ] && cp v.tmp $P/ocr/bang_doi_chieu.jsonl; }
for i in $(seq 1 150); do o=$(timeout 60 ./venv/bin/python -u kx.py n4.py 40); [ $((i%8)) = 0 ] && sv; echo "$o" | grep -q 'CHAIN3 DONE' && break; sleep 50; done
sv; echo "$o"; wc -l $P/ocr/*.jsonl $P/eval/ket_qua/*
