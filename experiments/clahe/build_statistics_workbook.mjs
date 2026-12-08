import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {Workbook,SpreadsheetFile} from '@oai/artifact-tool';

const project=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'../..');
const stats=path.join(project,'Results/CLAHE/segment_001/statistics');
const output=path.join(project,'outputs/clahe_statistics');
await fs.mkdir(output,{recursive:true});
const data=JSON.parse(await fs.readFile(path.join(stats,'measurements.json'),'utf8'));
const wb=Workbook.create();
const review=wb.worksheets.add('Review');
const measurements=wb.worksheets.add('Measurements');
const transmissions=wb.worksheets.add('Transmissions');
const definitions=wb.worksheets.add('Definitions');
const colName=i=>{let out='';for(i++;i>0;i=Math.floor((i-1)/26))out=String.fromCharCode(65+(i-1)%26)+out;return out;};
const pretty=s=>s.replaceAll('_',' ');
function formatTable(sheet,rows,keys,tableName){
  const n=rows.length+1,m=keys.length;
  const range=sheet.getRangeByIndexes(0,0,n,m);
  range.values=[keys,...rows.map(row=>keys.map(key=>row[key]??null))];
  range.format.font={name:'Arial',size:10,color:'#182537'};
  range.format.rowHeight=22;
  range.format.columnWidth=19;
  range.format.verticalAlignment='center';
  const header=sheet.getRangeByIndexes(0,0,1,m);
  header.format={fill:'#233B56',font:{name:'Arial',size:10,bold:true,color:'#FFFFFF'},wrapText:true,horizontalAlignment:'center',rowHeight:52};
  sheet.showGridLines=false;
  sheet.tables.add(`A1:${colName(m-1)}${n}`,true,tableName);
  sheet.freezePanes.freezeRows(1);sheet.freezePanes.freezeColumns(Math.min(3,m));
  keys.forEach((key,col)=>{
    const r=sheet.getRangeByIndexes(1,col,rows.length,1);
    if(rows.some(row=>typeof row[key]==='number')){
      r.setNumberFormat(/pixels|unique|levels|measured_sides|histogram_bins|^segment$|^event$/.test(key)?'#,##0':'0.0000');
    }
  });
  return keys;
}
const allKeys=Object.keys(data.images[0]);
formatTable(measurements,data.images,allKeys,'AllMeasurements');
formatTable(transmissions,data.events,Object.keys(data.events[0]),'PerTransmission');
formatTable(definitions,data.definitions,Object.keys(data.definitions[0]),'MetricDefinitions');
definitions.getRange('A:A').format.columnWidth=43;
definitions.getRange('B:B').format.columnWidth=25;
definitions.getRange('C:C').format.columnWidth=35;
definitions.getRange('D:D').format.columnWidth=95;
definitions.getRange('E:E').format.columnWidth=90;
definitions.getRangeByIndexes(1,3,data.definitions.length,2).format.wrapText=true;
definitions.getRangeByIndexes(1,0,data.definitions.length,5).format.rowHeight=48;
measurements.getRange(`A1:${colName(allKeys.length-1)}1`).format.rowHeight=60;
measurements.getRange('C:C').format.columnWidth=38;
transmissions.getRange('C:C').format.columnWidth=38;

review.showGridLines=false;review.tabColor='#233B56';
review.getRange('A2:M48').format.font={name:'Arial',size:10,color:'#182537'};
review.getRange('A2:M48').format.columnWidth=15;
review.getRange('A2:M48').format.rowHeight=24;
review.getRange('A2').values=[['CLAHE statistics for drone RF spectrograms']];
review.getRange('A2').format.font={name:'Arial',size:15,bold:true};
review.getRange('A3').values=[['36 filter applications + 4 baselines. First 5.24288 ms from each capture. Higher image contrast does not establish higher identification accuracy.']];
review.getRange('A4').values=[['Fidelity candidate: linear 16x16 / 0.005. Sharper edges: linear 16x16 / 0.01 or 8x8 / 0.03. Low-clip dB candidate: 16x16 / 0.005.']];
review.getRange('A5').values=[['Linear CLAHE collapses measured background to one level. Interpret contrast and edge gains together with texture and quantization statistics.']];
review.getRange('A6').values=[['Ratios compare to the matching baseline. TPR uses an annotation-calibrated <=1% background false-positive rate. Blank = mathematically unavailable.']];
review.getRange('A3:A6').format.font={name:'Arial',size:10,italic:true,color:'#4C5C70'};
const keys=['domain','sample','tile_grid','clip_limit','cnr_gain','tpr_at_1pct_fpr','frequency_boundary_jump_gain','time_boundary_jump_gain','ssim_signal','signal_rank_retention','signal_entropy_bits','background_highpass_gain','quantization_flag'];
const headers=['Input','Sample','Tile grid','Clip limit','CNR gain','TPR at <=1% FPR','Frequency edge gain','Time edge gain','Signal SSIM','Signal rank retention','Signal entropy (bits)','Background highpass gain','Quantization finding'];
review.getRange('A8:M8').values=[headers];
review.getRange('A8:M8').format={fill:'#233B56',font:{name:'Arial',size:10,bold:true,color:'#FFFFFF'},wrapText:true,horizontalAlignment:'center',rowHeight:44};
const formulas=data.images.map((r,i)=>keys.map(key=>{
  if(key==='tile_grid' && r.method==='baseline') return '="Baseline"';
  if(r[key]===null) return '=""';
  return `='Measurements'!${colName(allKeys.indexOf(key))}${i+2}`;
}));
review.getRange('A9:M48').formulas=formulas;
review.getRange('D9:L48').setNumberFormat('0.000');
review.getRange('D9:D48').setNumberFormat('0.000');
review.getRange('F9:F48').setNumberFormat('0.0%');
review.getRange('I9:J48').setNumberFormat('0.0000');
review.getRange('M8:M48').format.columnWidth=42;
review.getRange('G8:H48').format.columnWidth=18;
review.getRange('L8:L48').format.columnWidth=20;
review.tables.add('A8:M48',true,'ApplicationReview');
review.freezePanes.freezeRows(8);review.freezePanes.freezeColumns(3);
// Findings remain explicit text; color is only a secondary aid.
review.getRange('M9:M48').conditionalFormats.add('containsText',{
  text:'collapsed',format:{fill:'#FFF0D9',font:{color:'#8A4E00'}}});
review.getRange('L9:L48').conditionalFormats.add('cellIs',{
  operator:'greaterThan',formula:2,format:{fill:'#FCE4E4',font:{color:'#9C2525'}}});
review.getRange('L7').values=[['Red: >2x background highpass']];
review.getRange('L7').format.font={name:'Arial',size:9,color:'#9C2525'};

// Metric references accompany definitions rather than being repeated per row.
const start=data.definitions.length+4;
definitions.getRange(`A${start}:B${start+2}`).values=[
  ['Source','Reference'],
  ['Structural similarity','https://scikit-image.org/docs/stable/api/skimage.metrics.html#skimage.metrics.structural_similarity'],
  ['GLCM texture properties','https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.graycoprops']];
definitions.getRange(`A${start}:B${start}`).format.fill='#E7EDF3';
definitions.getRange(`A${start}:B${start}`).format.font.bold=true;
wb.recalculate();
const inspect=await wb.inspect({kind:'table',range:'Review!A8:L14',include:'values,formulas',tableMaxRows:7,tableMaxCols:12,maxChars:3500});
await fs.writeFile(path.join(output,'inspection.ndjson'),inspect.ndjson);
const errors=await wb.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#NUM!|#SPILL!',options:{useRegex:true,maxResults:20},maxChars:1500});
await fs.writeFile(path.join(output,'formula_scan.ndjson'),errors.ndjson);
console.log(inspect.ndjson);console.log(errors.ndjson);
const xlsx=await SpreadsheetFile.exportXlsx(wb);
await xlsx.save(path.join(output,'CLAHE_statistics.xlsx'));
const preview=await wb.render({sheetName:'Review',range:'A8:M19',scale:1.25,format:'png'});
await fs.writeFile(path.join(output,'review_preview.png'),new Uint8Array(await preview.arrayBuffer()));
for(const sheetName of ['Transmissions','Definitions']){
  const image=await wb.render({sheetName,range:sheetName==='Definitions'?'A1:D6':'A1:J7',scale:1,format:'png'});
  await fs.writeFile(path.join(output,sheetName.toLowerCase()+'_preview.png'),new Uint8Array(await image.arrayBuffer()));
}
console.log('Saved '+path.join(output,'CLAHE_statistics.xlsx'));
