"""Build a blind, self-contained annotation page (audio embedded): python make_rater_form.py
Send rater_form.html to the annotator; they send back the downloaded CSV."""
import base64, json
from pathlib import Path
import pandas as pd

d = pd.read_csv("results/negation_annotations.csv")
items = [{"path": r.path, "ref": r.ref, "hyp": str(r.hyp),
          "audio": base64.b64encode((Path("data") / r.path).read_bytes()).decode()}
         for r in d.itertuples()]
PAGE = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Negation annotation</title>
<style>body{font:17px/1.5 system-ui;max-width:700px;margin:auto;padding:16px}
div.i{border-top:1px solid #999;padding:16px 0}mark{background:#fd6;color:#000}
label{display:inline-block;margin:6px 16px 0 0}audio{width:100%}button{font:inherit;padding:8px 16px}</style>
<h2>Penilaian negasi / Negation rating</h2>
<p><b>Kalau hanya membaca ASR, apakah semua negasi di REF masih tersampaikan?</b> Kesalahan lain diabaikan.
<br>Selamat (preserved): sama, beda ejaan, menempel, atau diganti negasi semakna.
<br>Rusak (broken): hilang, atau jadi kata bermakna lain (orang, duduk).
<br>Bukan negasi: misalnya "aja" yang berarti "saja".</p>
<div id="list"></div><p id="count"></p><button id="dl">Unduh hasil (CSV)</button>
<script>
const D=__DATA__, KEY="neg-rating"; let saved={};
try{saved=JSON.parse(localStorage.getItem(KEY))||{}}catch(e){}
const esc=s=>s.replace(/&/g,"&amp;").replace(/</g,"&lt;");
const hi=s=>esc(s).replace(/\\b(ora|dudu|ojo|aja|durung|boten|mboten)\\b/gi,"<mark>$1</mark>");
const count=()=>document.getElementById("count").textContent=Object.keys(saved).length+" / "+D.length;
D.forEach((x,n)=>{const e=document.createElement("div");e.className="i";
e.innerHTML="<b>"+(n+1)+".</b> REF: "+hi(x.ref)+"<br>ASR: "+esc(x.hyp)+
'<audio controls preload="none" src="data:audio/wav;base64,'+x.audio+'"></audio>'+
[["preserved","Selamat"],["broken","Rusak"],["no_negation","Bukan negasi"]].map(([v,t])=>
'<label><input type="radio" name="q'+n+'" value="'+v+'"'+(saved[x.path]==v?" checked":"")+"> "+t+"</label>").join("");
e.addEventListener("change",ev=>{if(ev.target.type=="radio"){saved[x.path]=ev.target.value;
try{localStorage.setItem(KEY,JSON.stringify(saved))}catch(e){}count()}});
document.getElementById("list").appendChild(e)});count();
document.getElementById("dl").onclick=()=>{const a=document.createElement("a");
a.href=URL.createObjectURL(new Blob(["path,label\\n"+D.map(x=>x.path+","+(saved[x.path]||"")).join("\\n")],{type:"text/csv"}));
a.download="rater2.csv";a.click()};
</script>"""
Path("rater_form.html").write_text(PAGE.replace("__DATA__", json.dumps(items).replace("</", "<\\/")), encoding="utf-8")
print(len(items), "items -> rater_form.html")
