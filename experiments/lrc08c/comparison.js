// The per-trial reference table stores [sign+, sign-, top+, top-] at each end.
function comparisonRows(k, samples, old){
  const grid=new Map(samples.map(([t,a,b,p,n])=>[t,[Math.sign(a),Math.sign(b),p,n]]));
  const result=[];
  for(const j of [0,1,2,3]){
    const lo=grid.get(k)[j],hi=grid.get(k+1)[j];
    if(lo===hi)continue;
    const intervals=[1,16,128,1024].map((w,i)=>{
      const start=k-k%w,end=start+w;
      const a=grid.get(start)[j],b=grid.get(end)[j];
      const u=old[2*i][j],v=old[2*i+1][j];
      const status=a!==lo||b!==hi?"other":a===u&&b===v?"both":"shift";
      return {w,start,end,a,b,u,v,status};
    });
    result.push({j,intervals});
  }
  return result;
}
function drawPrecision(k){
  const el=$("precision");
  const marker=[record.trial,path(),k].join("/");
  if(el.dataset.site===marker)return;
  const old=JSON.parse($("w"+record.trial).textContent)[path()][k];
  const rows=comparisonRows(k,points,old);
  el.replaceChildren();
  add(el,"h3","","計算精度を変えて同じ交代が見える幅");
  add(el,"p","compact","上の変化を含む4区間を、注意の計算精度を変えて比べます。FP64 は例示を共有し、FP32 は全文を計算しています。");
  for(const {j,intervals} of rows){
    const select=x=>j>=2?word(x):(x===0?"同点":word(x>0?record.X:record.Y));
    const show=(a,b)=>select(a)+" → "+select(b);
    add(el,"h4","",(j%2?"負側":"正側")+"　"+(j<2?"二択":"首位"));
    const group=add(el,"section","");
    for(const {w,start,end,a,b,u,v,status} of intervals){
      const box=add(group,"div","");
      add(box,"div","measure","幅 "+fmt(w));
      add(box,"div","points",fmt(start)+" → "+fmt(end));
      for(const [label,x,y] of [["FP64",a,b],["FP32",u,v]]){
        const line=add(box,"div","");
        add(line,"span","sidelabel",label);
        add(line,"span","",show(x,y));
      }
      const [tag,color]=({both:["左右とも一致","one"],shift:["精度間で違いあり","two"],other:["幅を広げると別の選択","compact"]})[status];
      add(box,"div","tag "+color,tag);
    }
  }
  add(el,"p","compact","「左右とも一致」は最小区間と同じ選択が両精度の左端と右端で得られたことを示します。交代の回数や区間内の位置までは分かりません。幅を広げて FP64 の端の選択が変わった区間は集計の分母から外れます。");
  el.dataset.site=marker;
}
