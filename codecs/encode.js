/* Dedicated one-shot worker. Termination releases the encoder heap on cancel and completion. */
importScripts('./ffmpeg-core.js');
// Keep large binary data outside the WebAssembly heap. FFmpeg seeks back to
// the container header on close, so a sequential write-only pipe is insufficient.
function fileNode(fs,path){
  const fd=fs.open(path,'w+'),node=fd.node;
  fs.close(fd);
  node.stream_ops={...node.stream_ops};
  return node;
}
function installIO(fs,source,out,reader,type){
  const input=fileNode(fs,'/src');
  input.usedBytes=source.size;
  input.stream_ops.read=(_,buf,offset,count,pos)=>{
    const n=Math.min(count,source.size-pos);
    if(n<=0)return 0;
    buf.set(new Uint8Array(reader.readAsArrayBuffer(source.slice(pos,pos+n))),offset);
    return n;
  };
  const output=fileNode(fs,out),size=1024*1024,blocks=[];
  let active=-1;
  function page(i){
    if(i===active)return blocks[i];
    if(active>=0)blocks[active]=new Blob([blocks[active]]);
    active=i;
    return blocks[i]=blocks[i]?new Uint8Array(reader.readAsArrayBuffer(blocks[i])):new Uint8Array(size);
  }
  function transfer(buf,offset,count,pos,write){
    let n=0;
    while(n<count){
      const at=pos+n,start=at%size,len=Math.min(count-n,size-start);
      const block=page(Math.floor(at/size));
      if(write)block.set(buf.subarray(offset+n,offset+n+len),start);
      else buf.set(block.subarray(start,start+len),offset+n);
      n+=len;
    }
    if(write)output.usedBytes=Math.max(output.usedBytes,pos+n);
    return n;
  }
  output.stream_ops.write=(_,buf,off,n,pos)=>transfer(buf,off,n,pos,true);
  output.stream_ops.read=(_,buf,off,n,pos)=>transfer(buf,off,Math.min(n,output.usedBytes-pos),pos,false);
  return ()=>new Blob(blocks).slice(0,output.usedBytes,type);
}

self.onmessage=async({data:{source,format}})=>{
  try{
    const response=await fetch('./codec.bin');
    if(!response.ok)throw Error('未能載入編碼器');
    const wasmBinary=await new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
    const ff=await createFFmpegCore({wasmBinary:new Uint8Array(wasmBinary)});
    ff.setLogger(({type,message})=>{if(type==='stderr'&&/error|invalid|unknown|failed/i.test(message))console.warn(message)});
    let last=-1;
    ff.setProgress(({progress})=>{
      const percent=Math.min(99,Math.floor(progress*100));
      if(Number.isFinite(percent)&&percent>last){postMessage({percent});last=percent}
    });
    const mov=format==='mov',out='fm1.'+(mov?'mov':'mp4');
    const args=mov?['-c:v','prores_ks','-profile:v','2','-tag:v','apcn','-pix_fmt','yuv422p10le','-c:a','pcm_s16le']:
      ['-c:v','libx264','-preset','veryfast','-tune','zerolatency','-crf','17','-pix_fmt','yuv420p','-tag:v','avc1','-c:a','aac','-b:a','160k'];
    const type=mov?'video/quicktime':'video/mp4';
    let finish;
    if(typeof FileReaderSync==='function'){
      finish=installIO(ff.FS,source,out,new FileReaderSync(),type);
    }else{
      ff.FS.writeFile('/src',new Uint8Array(await source.arrayBuffer()));
      finish=()=>new Blob([ff.FS.readFile(out)],{type});
    }
    postMessage({percent:0});
    const code=ff.exec('-hide_banner','-loglevel','error','-threads','1','-i','/src','-map','0:v:0','-map','0:a:0?','-threads','1','-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2','-r','30',...args,'-ar','48000',out);
    if(code!==0)throw Error('轉檔失敗，請縮短選段再試。');
    const bytes=finish();
    if(bytes.size<512)throw Error('未能輸出影片。');
    postMessage({bytes});
  }catch(e){postMessage({error:e.message||'編碼器記憶體不足，請縮短影片。'})}
};
