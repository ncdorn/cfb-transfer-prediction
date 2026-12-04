// Append Figure 4 using saved matched-pretraining and later tuning results.
// Native scatter line endpoints encode the reported cluster-bootstrap bounds.
const C={ink:'#243746',gray:'#667581',rule:'#CCD6DE',blue:'#557C9A',teal:'#527F78',white:'#FFFFFF'};

export async function figureFour({presentation,input}) {
  if(presentation.slides.items.length!==3)throw new Error('Expected Figures 1–3 only');
  if(input.pretraining.length!==4||input.tuning.length!==2)throw new Error('Incomplete Figure 4 comparisons');
  const slide=presentation.slides.add({width:1280,height:760});slide.background.fill=C.white;
  function text(value,x,y,w,h=28,pt=13,bold=false,align='left',color=C.ink,name='Body') {
    const s=slide.shapes.add({geometry:'textbox',name,position:{left:x,top:y,width:w,height:h},
      fill:'none',line:{fill:'none',width:0}});
    s.text=value;s.text.style={typeface:'Arial',fontSize:`${pt}pt`,bold,color,
      alignment:align,verticalAlignment:'middle',insets:{left:2,right:2,top:0,bottom:0},wrap:'none'};return s;
  }
  function panel(letter,label,x) {
    text(`(${letter})`,x,91,40,28,15,true,'left',C.blue);
    text(label,x+42,91,526,28,15,false,'left',C.ink,'Panel heading');
  }
  text('Figure 4. Same-school pretraining and GRU fine-tuning',48,21,1184,37,20,true,'left',C.ink,'Title');
  panel('a','Pretrained versus scratch',48);
  panel('b','Subsequent pretrained-GRU tuning',664);
  text('Original search: 3 settings per variant',90,128,526,25,11,false,'left',C.gray);
  text('Expanded GRU search: 12 settings per variant',706,128,526,25,11,false,'left',C.gray);
  slide.shapes.add({geometry:'ellipse',name:'Athlete-cluster key',position:{left:333,top:174,width:9,height:9},
    fill:C.blue,line:{fill:C.blue,width:1}});
  text('Athlete-cluster 95% CI',350,163,254,27,11,false,'left',C.gray);
  slide.shapes.add({geometry:'rect',name:'Destination-school-cluster key',position:{left:683,top:174,width:9,height:9},
    fill:C.teal,line:{fill:C.teal,width:1}});
  text('Destination-school-cluster 95% CI',700,163,420,27,11,false,'left',C.gray);

  function forest(rows,left,centers,axisTitle) {
    const series=[{name:'No difference',xValues:[0,0],values:[.5,4.5],
      line:{fill:C.rule,width:1.2,style:'dashed'},marker:{symbol:'none'}}];
    for(const [g,color,symbol,offset] of [['athlete',C.blue,'circle',.085],['destination',C.teal,'square',-.085]]) {
      for(const [i,row] of rows.entries()) {
        const ci=row.groups[g].interval;const y=centers[i]+offset;
        if(ci[0]>ci[1]||ci[0]<-.06||ci[1]>.02)throw new Error('Interval outside shared x scale');
        series.push({name:`${row.label}, ${g}: 95% CI`,xValues:ci,values:[y,y],
          line:{fill:color,width:2},marker:{symbol:'none'}});
      }
      series.push({name:`${g} point differences`,xValues:rows.map(r=>r.groups[g].difference),
        values:centers.map(y=>y+offset),line:{fill:'none',width:0},marker:{symbol,size:6,fill:color}});
    }
    return slide.charts.add('scatter',{
      position:{left,top:210,width:568,height:420},
      scatterOptions:{style:'lineWithMarkers',varyColors:false},series,hasLegend:false,
      chartFill:C.white,chartLine:{fill:'none',width:0},plotAreaFill:C.white,plotAreaLine:{fill:'none',width:0},
      xAxis:{min:-.06,max:.02,majorUnit:.02,numberFormatCode:'0.00;-0.00;0',
        title:{text:axisTitle,textStyle:{typeface:'Arial',fontSize:'12pt',fill:C.ink}},
        textStyle:{typeface:'Arial',fontSize:'11pt',fill:C.gray},
        line:{fill:C.rule,width:1},majorGridlines:null,minorGridlines:null},
      yAxis:{min:.5,max:4.5,majorUnit:1,tickLabelPosition:'none',
        textStyle:{typeface:'Arial',fontSize:'12pt',fill:C.ink},
        line:{fill:'none',width:0},majorGridlines:null,minorGridlines:null}
    });
  }
  const charts=[forest(input.pretraining,48,[4,3,2,1],'Δ S (pretrained − scratch)'),
    forest(input.tuning,664,[4,2],'Δ S (tuned − original pretrained)')];
  for(const [rows,x,step] of [[input.pretraining,68,90.5],[input.tuning,684,181]]) {
    rows.forEach((row,i)=>{
      const delta=row.groups.athlete.difference.toFixed(4).replace('-','−');
      text(`${row.label}   (Δ = ${delta})`,x,224+i*step,530,25,11);
    });
  }
  input.tuning.forEach((row,i)=>{
    text(`S: ${row.scores.original.toFixed(4)} to ${row.scores.tuned.toFixed(4)}`,
      684,285+i*181,530,24,10.5,false,'left',C.gray);
  });
  text('Selected recipes use encoder LR × 0.1 and weight decay 0.1.',684,539,530,24,10.5,false,'left',C.gray);
  text('Negative differences favor pretraining in (a) and the tuned pipeline in (b)',48,655,1184,27,12,false,'center');
  text('2023/2024 development: 275/348 rate pairs, three seeds. Same scoring and shared horizontal scale in both panels.',48,706,1184,21,10,false,'left',C.gray);
  text('1,000 paired bootstrap draws. Intervals omit search uncertainty. Panel (b) selects and compares on reused development rows.',48,732,1184,20,9.5,false,'left',C.gray);
  slide.speakerNotes.text=input.notes;
  await presentation.render({slide:3});
  return {slide:slide.toSnapshot().aid,charts:charts.map(c=>c.toSnapshot().aid)};
}
