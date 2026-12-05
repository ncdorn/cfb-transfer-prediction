// Append Figure 3 to the existing deck. Input is the saved R4 report extract;
// confidence intervals are native scatter line series, never recomputed here.
const C={ink:'#243746',gray:'#667581',rule:'#CCD6DE',blue:'#557C9A',
  pale:'#EBF2F8',teal:'#527F78',mint:'#EBF4F1',white:'#FFFFFF'};

export async function figureThree({presentation,input}) {
  if(presentation.slides.items.length!==2)throw new Error('Expected Figures 1 and 2 only');
  if(input.rows.length!==4)throw new Error('Four architecture comparisons are required');
  const slide=presentation.slides.add({width:1280,height:760});
  slide.background.fill=C.white;
  function text(value,x,y,w,h=28,pt=13,bold=false,align='left',color=C.ink,name='Body') {
    const s=slide.shapes.add({geometry:'textbox',name,position:{left:x,top:y,width:w,height:h},
      fill:'none',line:{fill:'none',width:0}});
    s.text=value;s.text.style={typeface:'Arial',fontSize:`${pt}pt`,bold,color,
      alignment:align,verticalAlignment:'middle',insets:{left:2,right:2,top:0,bottom:0},wrap:'none'};
    return s;
  }
  function rect(name,x,y,w,h,fill=C.white,edge=C.blue) {
    return slide.shapes.add({geometry:'roundRect',name,position:{left:x,top:y,width:w,height:h},
      fill,borderRadius:3,line:{fill:edge,width:1.4}});
  }
  function connect(a,b,fromSide='right',toSide='left') {
    return slide.shapes.connect(a,b,{kind:fromSide==='right'&&toSide==='left'?'straight':'elbow',
      fromSide,toSide,line:{fill:C.ink,width:1.4},tail:{type:'triangle',width:'sm',length:'sm'}});
  }
  function panel(letter,label,x,y,w) {
    text(`(${letter})`,x,y,40,28,15,true,'left',C.blue);
    text(label,x+42,y,w-42,28,15,false,'left',C.ink,'Panel heading');
  }
  text('Figure 3. Sequence modeling versus flattened history',48,21,1184,37,20,true,'left',C.ink,'Title');
  panel('a','Matched input information and prediction targets',48,83,1184);
  let token;
  for(const [i,label] of ['t − 3','t − 2','t − 1'].entries()) {
    token=rect('Season history token',85+i*89,152,70,75);
    text(label,85+i*89,158,70,25,12,false,'center');
    for(let j=0;j<3;j++)rect('Schematic input feature',98+i*89,192+j*7,44,2,C.pale,C.pale);
  }
  text('Three calendar slots',67,243,285,25,12,false,'center');
  text('Values + masks + position',67,270,285,23,10,false,'center',C.gray);
  const mlp=rect('Flattened-history MLP',513,135,250,52,C.white,C.blue);
  text('Flatten + MLP',513,135,250,52,14,false,'center');
  const gru=rect('Ordered-history GRU',513,227,250,52,C.pale,C.blue);
  text('GRU over seasons',513,227,250,52,14,false,'center');
  connect(token,mlp);connect(token,gru);
  const output=rect('Shared rate targets',958,171,255,74,C.mint,C.teal);
  text('Count/game + yards/game',958,180,255,28,13,false,'center');
  text('Same target definition and cohort',958,214,255,24,10,false,'center',C.gray);
  connect(mlp,output);connect(gru,output);

  panel('b','Player-only inputs',48,340,566);
  panel('c','With destination context',664,340,568);
  function forest(context,left) {
    const rows=input.rows.filter(r=>r.context===context);
    const series=[{name:'No difference',xValues:[0,0],values:[.5,2.5],
      line:{fill:C.rule,width:1.2,style:'dashed'},marker:{symbol:'none'}}];
    for(const [g,color,symbol,offset] of [['athlete',C.blue,'circle',.085],['destination',C.teal,'square',-.085]]) {
      for(const [i,row] of rows.entries()) {
        const y=2-i+offset;const ci=row.groups[g].interval;
        if(ci[0]>ci[1]||ci[0]<-.06||ci[1]>.02)throw new Error('Interval outside declared axis');
        series.push({name:`${row.initialization}, ${g}: 95% CI`,xValues:ci,values:[y,y],
          line:{fill:color,width:2},marker:{symbol:'none'}});
      }
      series.push({name:`${g} point differences`,xValues:rows.map(r=>r.groups[g].difference),
        values:rows.map((_,i)=>2-i+offset),line:{fill:'none',width:0},
        marker:{symbol,size:6,fill:color}});
    }
    return slide.charts.add('scatter',{
      position:{left,top:388,width:568,height:274},
      scatterOptions:{style:'lineWithMarkers',varyColors:false},series,hasLegend:false,
      chartFill:C.white,chartLine:{fill:'none',width:0},plotAreaFill:C.white,
      plotAreaLine:{fill:'none',width:0},
      xAxis:{min:-.06,max:.02,majorUnit:.02,numberFormatCode:'0.00;-0.00;0',
        title:{text:'Δ S (GRU − MLP)',textStyle:{typeface:'Arial',fontSize:'12pt',fill:C.ink}},
        textStyle:{typeface:'Arial',fontSize:'11pt',fill:C.gray},
        line:{fill:C.rule,width:1},majorGridlines:null,minorGridlines:null},
      yAxis:{min:.5,max:2.5,majorUnit:1,tickLabelPosition:'none',
        textStyle:{typeface:'Arial',fontSize:'12pt',fill:C.ink},
        line:{fill:'none',width:0},majorGridlines:null,minorGridlines:null}
    });
  }
  const charts=[forest('player',48),forest('destination',664)];
  for(const [context,x] of [['player',68],['destination',684]]) {
    for(const [i,row] of input.rows.filter(r=>r.context===context).entries()) {
      const difference=row.groups.athlete.difference.toFixed(4).replace('-','−');
      text(`${row.initialization}   (Δ = ${difference})`,x,397+i*108,440,25,11);
    }
  }
  slide.shapes.add({geometry:'ellipse',name:'Athlete-cluster key',position:{left:333,top:305,width:9,height:9},
    fill:C.blue,line:{fill:C.blue,width:1}});
  text('Athlete-cluster 95% CI',350,294,254,27,11,false,'left',C.gray);
  rect('Destination-cluster key',683,305,9,9,C.teal,C.teal);
  text('Destination-school-cluster 95% CI',700,294,420,27,11,false,'left',C.gray);
  text('Negative differences favor the GRU',48,669,1184,26,12,false,'center',C.ink);
  text('2023/2024 development: 275/348 rate pairs. Equal year, position and target weights, three seeds.',48,707,1184,20,10,false,'left',C.gray);
  text('1,000 paired bootstrap draws. Intervals condition on selected settings and exclude search uncertainty. Later GRU tuning excluded.',48,732,1184,20,9.5,false,'left',C.gray);
  slide.speakerNotes.text=input.notes;
  await presentation.render({slide:2});
  return {slide:slide.toSnapshot().aid,charts:charts.map(c=>c.toSnapshot().aid)};
}
