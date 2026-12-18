import requests,websocket,json,base64,time
from pathlib import Path
ws=websocket.create_connection(next(t for t in requests.get('http://localhost:9225/json').json() if t['type']=='page')['webSocketDebuggerUrl']);seq=0
def call(method,params={}):
 global seq
 seq+=1;ws.send(json.dumps({'id':seq,'method':method,'params':params}))
 while True:
  msg=json.loads(ws.recv())
  if msg.get('id')==seq:return msg.get('result',msg)
def ev(s):return call('Runtime.evaluate',{'expression':s,'returnByValue':True})['result'].get('value')
call('Page.enable');call('Page.navigate',{'url':'file:///home/hello/workroot/LLM_Knowledge/MiniMax_Sparse_Attention_v2_Summary.html'});time.sleep(.5)
for width in [1440,390]:
 call('Emulation.setDeviceMetricsOverride',{'width':width,'height':1000,'deviceScaleFactor':1,'mobile':width==390});time.sleep(.2)
 print('viewport',width,ev('JSON.stringify({innerWidth,body:document.body.scrollWidth,errors:[...document.querySelectorAll("a[href^=\\"#\\"]")].filter(a=>!document.querySelector(a.getAttribute("href"))).length})'))
 call('Runtime.evaluate',{'expression':'window.scrollTo(0,0)'})
 data=call('Page.captureScreenshot',{'format':'png'})['data'];Path(f'tmp/minimax_msa/verified-{width}.png').write_bytes(base64.b64decode(data))
call('Emulation.setDeviceMetricsOverride',{'width':1440,'height':1000,'deviceScaleFactor':1,'mobile':False})
print('svg bounds',ev('JSON.stringify([...document.querySelectorAll("svg")].map(s=>[...s.querySelectorAll("text")].filter(t=>{let b=t.getBBox();return b.x<0||b.x+b.width>s.viewBox.baseVal.width||b.y<0||b.y+b.height>s.viewBox.baseVal.height}).map(t=>t.textContent)))'))
for i in range(10):
 r=ev(f'(()=>{{let r=document.querySelectorAll("figure")[{i}].getBoundingClientRect();return {{x:r.x,y:r.y+scrollY,width:r.width,height:r.height,scale:1}}}})()')
 data=call('Page.captureScreenshot',{'format':'png','clip':r,'captureBeyondViewport':True})['data'];Path(f'tmp/minimax_msa/figure-{i+1}.png').write_bytes(base64.b64decode(data))
ws.close()
