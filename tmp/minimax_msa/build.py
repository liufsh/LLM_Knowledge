from pathlib import Path
from html import escape as esc
import re
root=Path('/home/hello/workroot/LLM_Knowledge')
css=re.search(r'<style>(.*?)</style>',(root/'MSA_Summary.html').read_text(),re.S)[1]
css+='\n.hero h1{font-size:49px}.graphic svg{font-family:inherit}.table-wrap td:first-child{min-width:130px}.legend{font-size:13px;color:#647787}.diagram-note{font-size:12px;color:#647787}.metric strong{font-size:28px}.number-tag{font-size:11px;letter-spacing:1px;color:#087f8c;font-weight:700}.wide-table{min-width:680px}@media(max-width:600px){.hero h1{font-size:38px}}'
teal='#087f8c';blue='#6680a9';gold='#bd8241';purple='#8268ad';ink='#223f50'
seq=0
def start(w,h,title):
 global seq
 seq+=1
 return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="{esc(title)}"><title>{esc(title)}</title><defs><marker id="a{seq}" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8" fill="#6a8093"/></marker></defs>'
def tx(x,y,t,size=16,c=ink,a='start'):
 return f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" text-anchor="{a}">{esc(str(t))}</text>'
def box(x,y,w,h,lines,fill='#edf7f6'):
 s=f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="#b9d7df"/>'
 for i,t in enumerate(lines):s+=tx(x+w/2,y+h/2+(i-(len(lines)-1)/2)*23+5,t,16 if i==0 else 14,a='middle')
 return s
def arr(points,label='',x=0,y=0):
 return f'<polyline points="{points}" fill="none" stroke="#6a8093" stroke-width="2" marker-end="url(#a{seq})"/>'+ (tx(x,y,label,13) if label else '')
def fig(s,cap):return '<figure><div class="graphic">'+s+'</svg></div><figcaption>'+cap+'</figcaption></figure>'
def table(headers,rows):
 return '<div class="table-wrap"><table><thead><tr>'+''.join('<th>'+str(x)+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def bar(names,vals,title,maxval=100,suffix='%',colors=None):
 h=70+48*len(vals);s=start(920,h,title)
 for t in range(6):
  v=t*maxval/5;x=290+v/maxval*520;s+=f'<path d="M{x},30 V{h-18}" stroke="#e3ebef"/>'+tx(x,21,f'{v:g}',12,a='middle')
 for i,(n,v) in enumerate(zip(names,vals)):
  y=42+i*48;c=(colors or [teal]*len(vals))[i]
  s+=tx(273,y+19,n,14,a='end')+f'<rect x="290" y="{y}" width="{v/maxval*520}" height="28" rx="5" fill="{c}"/>'+tx(300+v/maxval*520,y+20,f'{v:g}{suffix}',14)
 return s
# 1 architecture
s=start(960,490,'MSA2 双分支架构及两层 lookahead')
s+=tx(25,28,'INDEX BRANCH · 提前选择',16,teal)+tx(665,28,'MAIN BRANCH · 当前层计算',16,teal)
s+=box(25,50,260,76,['第 n−2 层 pre-MoE 状态','stop-gradient → 第 n 层 Norm'])+box(25,170,260,78,['第 n 层 Indexer','16 个 Qᴵ 头 · 1 个 Kᴵ 头','每头 128 维'])+arr('155,126 155,170')
s+=box(345,170,260,78,['Softmax Pool','每 4 个索引键压缩成 1 个','每个 16-token 块有 4 个窗口'])+arr('285,209 345,209')
s+=box(345,300,260,78,['Max-Max → Top-128 块','跨 16 个索引头与块内窗口取 max','所有主查询头共享选中集合'])+arr('475,248 475,300')
s+=box(665,50,270,76,['第 n 层当前隐藏状态','128 个 Q 头 · 1 个共享 KV 头'])+box(665,170,270,78,['共享缓存向量 c：256 维','K：64 维 RoPE + 192 维非旋转','V：只取 192 维非旋转部分'])+arr('800,126 800,170')
s+=box(665,300,270,78,['选中 token 上的精确 softmax','每 query 预算 128 × 16 = 2048','因果掩码仍然有效'])+arr('605,339 665,339')+arr('800,248 800,300')
s+=box(665,420,270,50,['输出投影 → 残差 / MoE'])+arr('800,378 800,420')
s+=tx(25,428,'索引键压缩；主分支 KV 不沿序列做 4-token 池化。',15)+tx(25,456,'前两层没有提前两层的输入，使用各自当前层状态。',14,'#647787')
architecture=fig(s,'图 1 · 根据论文图 1、§2.2、公式 (2)–(5) 重绘（pp.1、5）。省略部分归一化、RoPE 和缓存读写细节。')
# 2 shared KV
s=start(960,285,'共享 KV 缓存与 rotary-free value')
s+=tx(20,30,'每 token、每层：只存一份 256 维表示',17,teal)
s+=box(20,60,250,80,['共享向量 c = [cᴿ ; cᴺ]','64 维 + 192 维'])
s+=box(370,35,565,65,['Key = [RoPE(cᴿ) ; cᴺ]','256 维，参与 QKᵀ 寻址'])+arr('270,85 320,85 320,67 370,67')
s+=box(370,150,565,65,['Value = cᴺ','192 维，参与 PV 内容汇总；不旋转、不逆旋转'])+arr('270,115 320,115 320,182 370,182')
s+=tx(25,255,'同一份表示同时支持“在哪里找”和“读取什么”；V 不是完整的旋转后 K。',16)
kvfig=fig(s,'图 2 · 共享表示与 rotary-free value。依据 §3.1.2–3.1.3、公式 (2)（pp.5、7–8）。')
# 3 pooling
s=start(960,325,'Softmax Pool 窗口压缩原理')
s+=tx(25,28,'一个 16-token 逻辑块 = 四个互不重叠的 4-token 窗口',16,teal)
for i in range(16):
 x=25+i*56;s+=f'<rect x="{x}" y="50" width="46" height="35" rx="5" fill="{teal if i%4==1 else "#e4eef2"}"/>'+tx(x+23,73,f'k{i+1}',12,'white' if i%4==1 else ink,'middle')
for i in range(4):
 x=25+i*224;s+=box(x,135,214,60,['可学习 probe q̂','softmax 权重 w₁…w₄'])+arr(f'{x+107},85 {x+107},135')+box(x+45,240,124,45,[f'压缩键 k̄{i+1}'])+arr(f'{x+107},195 {x+107},240')
s+=tx(25,313,'绿色仅示意“显著 token”，不代表固定权重；probe 属于该层，不由当前查询逐次生成。',13,'#647787')
poolfig=fig(s,'图 3 · 索引键经 RoPE 后，以窗口为单位学习非均匀池化。依据图 8、§3.4.2（pp.19–20）。权重是机制示意，未绘制虚构实验数值。')
# 4 lookahead timeline
s=start(960,350,'两层 lookahead 将索引及 KV 搬运与先前计算重叠')
s+=tx(25,28,'无 lookahead：索引与搬运串在当前层之前',17,teal)
s+=box(25,55,190,52,['Indexer n'])+arr('215,81 250,81')+box(250,55,240,52,['选中 KV：Host → GPU'])+arr('490,81 525,81')+box(525,55,180,52,['Attention n'])+arr('705,81 740,81')+box(740,55,190,52,['MoE n'])
s+=tx(25,150,'2-layer lookahead：利用更早隐藏状态启动第 n 层自己的索引器',17,teal)
s+=tx(25,195,'主计算',14)+box(125,167,165,45,['Attn n−2'])+box(300,167,165,45,['MoE n−2'])+box(475,167,165,45,['Attn n−1'])+box(650,167,165,45,['MoE n−1'])+box(825,167,110,45,['Attn n'])
s+=tx(25,253,'辅助计算',14)+box(300,225,185,45,['Indexer n'], '#eeeaf6')+arr('285,212 285,247 300,247')
s+=tx(25,311,'拷贝引擎',14)+box(495,283,320,45,['选中 KV 预取：Host → GPU'],'#fff3e4')+arr('485,247 495,247 495,283')+arr('815,305 880,305 880,212')
timing=fig(s,'图 4 · 基于论文图 4（p.15）的简化时序示意，方框宽度不代表实测耗时。索引计算可与 EP 通信重叠，KV 预取利用跨两层的调度窗口。')
#5 training
s=start(960,315,'索引器窗口级 KL 训练与 stop-gradient')
s+=box(25,40,300,100,['主分支 Teacher','128 个 query heads → 16 组','组内平均注意力概率'])+box(25,195,300,80,['窗口概率 Pₕ,ɡ','先 token softmax，再窗口求和'])+arr('175,140 175,195')
s+=box(635,40,300,100,['索引器 Student','可学习 probe + Qᴵ / Kᴵ 投影','先池化 key，再计算窗口 logits'])+box(635,195,300,80,['共享 LSE 的学生权重','抑制跨 head 的 logit 偏置漂移'])+arr('785,140 785,195')
s+=box(380,195,200,80,['窗口级 KL','只更新索引器与 probe'])+arr('325,235 380,235')+arr('635,235 580,235')
s+=tx(355,45,'Teacher 与索引器输入均 detach',13,teal)+tx(355,77,'KL 不反向改变 backbone',13)+tx(355,110,'排除当前 query 所在 local block',13)+tx(355,142,'避免窗口池化引入未来 token',13)
trainfig=fig(s,'图 5 · 根据图 2、图 8、§3.2.2 与 §3.4.2（pp.10–12、19–20）重绘。离散 Top-k 通过辅助蒸馏监督训练，不对索引选择本身直接求导。')
#6 perf grouped bars
perf=[[.23,.09,.96,.70],[2.32,.83,2.41,3.88],[3.57,.96,3.26,6.30],[1,1,1,1],[3.98,1.54,4.48,8.00]]
models=['QSA','GLM DSA','V4-Pro CSA','MSA','MSA2'];cols=['#ceb475',purple,blue,'#c4cad2',teal]
s=start(960,420,'不同注意力内核相对于 MSA 的 TFLOP/s')
for yv in [0,2,4,6,8]:
 y=315-yv*30;s+=f'<path d="M50,{y} H930" stroke="#e1e9ee"/>'+tx(40,y+4,f'{yv}×',12,a='end')
for g,title in enumerate(['BF16 Forward','BF16 Backward','FP8 Prefill','FP8 Decode']):
 for j in range(5):
  v=perf[j][g];x=70+g*220+j*36;y=315-v*30
  s+=f'<rect x="{x}" y="{y}" width="27" height="{v*30}" rx="3" fill="{cols[j]}"/>'+tx(x+13, y-7,f'{v:.2f}',11,a='middle')
 s+=tx(155+g*220,345,title,14,a='middle')
for j,n in enumerate(models):
 x=100+j*160;s+=f'<rect x="{x}" y="380" width="16" height="12" rx="2" fill="{cols[j]}"/>'+tx(x+23,391,n,13)
s+=tx(50,25,'有用注意力 FLOPs / 秒，MSA = 1×；越高越好',16)
perffig=fig(s,'图 6 · 原图 13（p.26）的标注值逐项重绘。各方法使用其各自模型的 head 配置；backward 计入概率重算。这里比较内核有效吞吐，不是统一配置的端到端 tokens/s。')
#7 indexer bottleneck stacked
hist=['64K','128K','256K','384K','512K','1008K'];index=[27.5,43.8,76.5,109.1,141.8,268.3];total=[165.5,181.8,214.5,247.1,279.8,406.3];shares=[16.6,24.1,35.7,44.2,50.7,66.0]
s=start(950,390,'压缩前索引器耗时随历史长度上升')
for val in [0,100,200,300,400]:
 y=300-val*.58;s+=f'<path d="M55,{y} H910" stroke="#e1e9ee"/>'+tx(42,y+4,str(val),12,a='end')
for i,h in enumerate(hist):
 x=85+i*139;y=300-total[i]*.58
 s+=f'<rect x="{x}" y="{y}" width="75" height="{(total[i]-index[i])*.58}" fill="#c7d5df"/><rect x="{x}" y="{300-index[i]*.58}" width="75" height="{index[i]*.58}" fill="{teal}"/>'
 s+=tx(x+37,y-10,total[i],13,a='middle')+tx(x+37,327,h,14,a='middle')+tx(x+37,355,f'{shares[i]}%',14,teal,'middle')
s+=tx(55,24,'总 prefill 时间（ms）；青色为 Indexer，灰色为其他部分',15)+tx(55,382,'下方百分比：Indexer / 总 prefill；每次输入 chunk 固定为 16K tokens。',13,'#647787')
indexfig=fig(s,'图 7 · 表 6（p.18），索引键压缩之前的大模型测量。其他部分 = 总时间 − Indexer 时间，为本报告计算；不能从该表直接推得压缩后的整模型加速比。')
#8 lookahead quality
lookfig=fig(bar(['无 lookahead','m=1，pre-attention','m=2，pre-MoE（采用）','m=2，pre-attention'],[81.8,74.8,70.2,70],'未重新训练时的 RULER-32K MK 准确率',colors=[blue,blue,teal,blue]),'图 8 · 表 5（p.17）的 training-free 消融。大模型直接切换输入来源、未额外训练；正式方案会继续训练以恢复能力。')
#9 limitations
limitfig=fig(bar(['全部 68 层索引键压缩','仅 5 个关键层不压缩','所有层不压缩'],[74.50,93.38,94.50],'单 token 检索的分层压缩消融',colors=[gold,teal,blue]),'图 9 · 表 11（p.49）：128K 上下文、800 条提示，准确率越高越好。中间方案让第 32、21、15、28、26 层保持不压缩；默认 MSA2 仍在所有层使用 4× 压缩。')
#10 communication
commfig=fig(bar(['直接交换','两阶段层次交换','三阶段层次交换'],[266.9,51.4,39.2],'跨节点通信负载最大值',maxval=300,suffix='K',colors=[gold,blue,teal]),'图 10 · 原图 18（p.30）：1,000 个 512K packing microbatches、CP=64。纵项是交换策略，横轴为每批各 rank 发送量最大值的跨批均值，单位 K KV tokens。并非单个样本曲线的最大值。')
# tables
config=table(['配置项','MSA（MiniMax v1）','MSA2'],[
['主分支 Q / KV heads','64 / 4，GQA，组大小 16','128 / 1，MQA，组大小 128'],['Q/K head 维度','128','256'],['K 与 V','分别缓存','共享表示；V 只取 192 个非旋转维度'],['逻辑选择块','128 tokens','16 tokens'],['主分支缓存 / token / layer','4 × 2 × 128 = 1024 元素','1 × 256 = 256 元素'],['索引分支','每个 GQA 组一个索引头','16 个索引头，128 维；统一选块'],['索引键缓存','每 token 一个 key','每 4 tokens 一个 key'],['调度','当前层索引与 KV 加载','提前两层索引 + 预取']])
compression=table(['RULER-24K','未压缩','Softmax Pool 4×','差值 / 百分点'],[[n,f'{a:.2f}',f'{b:.2f}',f'{b-a:+.2f}'] for n,a,b in zip(['CWE','FWE','MK','MQ','MV','QA1','QA2','VT'],[99.72,99.47,98.60,99.90,97.65,72,58.6,100],[99.96,98.73,99.2,100,96.5,73.4,59.6,100])])
heads=table(['小模型任务','128 / Separate','128 / Shared','256 / Separate','256 / Shared'],[['MMLU','48.0','46.8','48.8','50.3'],['BBH','41.5','39.9','42.5','43.0'],['GSM8K','35.2','31.6','34.3','34.8'],['BigCodeBench','18.9','16.3','19.7','20.6'],['RULER-32K MK','70.0','78.2','79.0','80.5'],['RULER-32K FWE','80.8','80.6','85.4','93.4']])
# document
parts=[]
def section(id,num,title,content):parts.append(f'<section id="{id}"><h2><span class="num">{num}</span>{title}</h2>{content}</section>')
section('overview','01 / WHAT CHANGED','不只减少 FLOPs，还要让 GPU 高效执行',f'''<p class="lead">MSA2 保留“索引分支选块、主分支精确计算注意力”的双分支结构，围绕 GPU 数据复用、softmax 指数运算和跨层调度重新设计，将较低的理论计算量转化为实际的内核效率。</p><p>论文报告：MSA2 部署在 MiniMax-M4 的每个注意力层中，M4 为 2.74T 参数 MoE 模型。这个规模是论文的应用背景，不能与后文的小规模消融实验混为一谈。</p><div class="cards"><div class="card"><strong>算得更密：共享 KV + MQA</strong><p>128 个 query heads 复用同一份 KV，改善每次内存读取的利用率；256 维 head 增加每次指数计算对应的矩阵工作量。</p></div><div class="card"><strong>选得更省：无指数块评分</strong><p>16 个索引头用原始 logits 的 Max-Max 归约选块；训练时校准跨头尺度，推理评分无需逐头 softmax。</p></div><div class="card"><strong>扫描更少：Softmax Pool</strong><p>每 4 个索引键合成一个可学习加权表示，索引键缓存和打分矩阵乘法缩至约 1/4。</p></div><div class="card"><strong>等得更少：两层 lookahead</strong><p>利用更早的隐藏状态提前产生目标层选块结果，将索引和 KV 预取与前面层的计算、通信重叠。</p></div></div><div class="note">名称说明：本文的 <strong>MSA / MSA2 是 MiniMax Sparse Attention</strong>。它与此前另一篇论文中的 Memory Sparse Attention 是不同工作；本报告没有套用后者的文档检索、100M 记忆库或 Memory Interleave 机制。</div><p class="small">来源：摘要、§1–2（pp.1、3–5）。本文仅解读提供的 52 页 PDF，实验为论文报告，未独立复现。</p>''')
section('architecture','02 / THE COMPLETE DESIGN','双分支架构与关键超参数',architecture+config+'''<p class="small">配置来源：§2.1–2.2、§3.1.2（pp.4–7）。MSA 的 64 个 Q heads 由 4 KV heads × 16 组大小得到；缓存元素数为按维度计算，不包含量化 scale、元数据及其他模型内存。</p><h3>一次 query 如何计算？</h3><ol><li><strong>准备索引表示：</strong>目标层自己的索引器读取提前两层的 pre-MoE 状态，投影得到 16 个 Qᴵ 与共享 Kᴵ。</li><li><strong>计算块分数：</strong>对压缩索引键做点积，在索引头和每个逻辑块内的窗口上取最大。</li><li><strong>挑选 Top-128 块：</strong>保留当前 local block，维持因果可见性；所有 128 个主查询头共享选择结果。</li><li><strong>读取主分支 KV：</strong>按需载入选中块中原始 token 粒度的共享 KV。</li><li><strong>精确稀疏注意力：</strong>在选中 token 集上执行标准 softmax attention，输出经投影进入后续网络。</li></ol><div class="formula">B = 16，k = 128，单 query token 预算 T = kB = 2048<br>sᵢᵦ = max<sub>h≤16</sub> max<sub>窗口 Wɡ⊆块 Bᵦ</sub> ⟨qᴵ<sub>h,i</sub>, k̄ᴵ<sub>g</sub>⟩ / √128<br>Iᵢ = TopK<sub>b</sub>(sᵢᵦ, 128)， Sᵢ = 选中块中因果可见的 token 集合</div><p>2048 是选中块对应的 token 预算，早期位置或 local block 内受因果掩码限制时，可见 token 数可以更少。索引压缩不把主分支的 2048 个 token 再池化为 512 个 value。</p>''')
section('main','03 / MAIN BRANCH','共享 KV：减少缓存，同时提升数据复用',kvfig+'''<h3>为什么选择 128 个 Q heads、256 维 head？</h3><p>旧版 GQA 每份 KV 在同一位置只服务 16 个查询头，填充 GPU 矩阵运算块较困难。MSA2 的组大小 G=128，使同一份 KV 被更多查询头复用，从而采用 Q-outer / KV-inner 内核：固定 query 位置及其 heads，遍历选中的 KV 块。</p><div class="formula">矩阵算术强度 ≈ 2G(dₕ + dᵥ) / s<sub>KV</sub><br>每次 softmax 指数运算对应的矩阵 FLOPs = 2(dₕ + dᵥ)</div><p>扩大 G 与共享 K/V 可提高数据复用；增加 head 维度有助于用矩阵运算掩盖指数运算延迟，但并不会单独提高固定精度、分离 KV 情况下的算术强度。更大的 head 也占用更多片上存储，因此论文在 256 维处折中。</p><h3>“共享”并不意味着 K 和 V 完全相同</h3><p>共享向量有 64 个旋转维度和 192 个非旋转维度。K 使用完整向量，其中 64 维应用 RoPE；V 只使用非旋转的 192 维。这样不需要在输出端逆旋转，避免低精度下先旋转再逆旋转产生的数值误差放大。</p><p>主缓存由 1024 元素降至 256 元素，即缩至 1/4。若仅作同精度换算，BF16 对应 2048 → 512 字节，FP8 对应 1024 → 256 字节；这些是<strong>每 token、每层的向量载荷</strong>，不是整模型显存。</p><h3>容量也有代价：窄 head 上强行共享会损伤质量</h3>'''+heads+'''<p class="small">表格节选自原表 1（p.8），各实验匹配计算量、激活参数与 512 元素/token/layer 缓存预算，因此调整了 head 数；表头 128/256 为 head dimension，不是部署模型完整配置。数值为原表分数，越高越好。</p><p>在 128 维下，Shared 的通用任务表现普遍下降；256 维下，Shared 与 Separate 相近或更好。作者据此将双重寻址/内容角色的容量瓶颈作为解释。</p><div class="caution">Rotary-free 的主要动机是数值稳定，并非所有单项指标都提高。原表 2 的小模型实验中，RULER-32K MK 从 VO-RoPE 的 89.3 降到 82.3，而 FWE 从 61.2 升到 75.8；论文的判断是“未见系统性退化”。</div><p class="small">来源：§3.1、表 1–2（pp.6–9）、§4.1 公式 (19)–(26)（pp.22–23）、附录 B。</p>''')
section('index','04 / INDEX BRANCH','Max-Max 评分、共享归一化与可学习压缩','''<h3>推理评分为什么能去掉 exp？</h3><p>单索引头中，softmax 是保序变换，原始 logit 与 softmax 概率产生相同排序；但多头聚合时，每个头的 LSE 归一化常数不同，直接比较 raw logits 不保证等价。MSA2 选择在训练中约束跨头尺度，使推理时可以用点积与 max 归约完成块评分。</p><div class="formula">带逐头归一化：max<sub>h,j</sub>(sₕⱼ − LSEₕ)<br>MSA2 推理：max<sub>h,j</sub>sₕⱼ<br>仅当各头归一化常数一致时，上述排名严格相同。</div><p>“无指数”特指<strong>索引块评分路径</strong>。主注意力仍有 softmax，Softmax Pool 权重也用 softmax，训练时的 KL 仍涉及指数与归一化。</p><h3>为什么不用平均池化？</h3><p>索引头常把高分集中到少数关键 token。平均池化会稀释这些峰值，使关键块的分数被背景块压过。Softmax Pool 用每层一个可学习 probe 为窗口内各 key 分配非均匀权重：</p><div class="formula">wⱼ = softmax<sub>j∈Wɡ</sub>(⟨q̂, kᴵⱼ⟩ / √dᴵ)， C = |Wɡ| = 4<br>k̄ᴵɡ = Σ<sub>j∈Wɡ</sub> wⱼ kᴵⱼ</div>'''+poolfig+'''<p>池化发生在文档内部的连续窗口、且在索引键应用 RoPE 之后。probe 用校准数据中跨 token、跨索引头的 query 均值初始化，再参与训练。该 probe 是层级参数，缓存表示可供后续查询复用。</p><div class="note"><strong>4× 压缩的作用范围：</strong>减少索引 key 存储和 QᴵKᴵ 矩阵乘法工作量；不减少原序列中 16-token 块的数量，因此 Top-k 候选数仍约为 N/16。</div><p class="small">来源：§3.2.1（p.10）、§3.4（pp.18–20）、§4.1（pp.23–24）。</p>''')
section('training','05 / TRAIN THE INDEXER','用主注意力监督索引，而不是对 Top-k 求导',trainfig+'''<p>将 128 个主查询头划成 16 组，每组 8 个。组内平均注意力分布作为相应索引头的 teacher；只在选中 token/窗口上计算蒸馏，不额外计算稠密 teacher。主分支 teacher 和索引输入都 stop-gradient，辅助损失只更新索引分支及池化参数。</p><div class="formula">L<sub>KL</sub> = L<sub>distill</sub> + L<sub>head</sub><br>L<sub>distill</sub> = (1/Hᴵ) Σₕ KL(pₕ ∥ p̂ₕ)<br>πₕ = softmaxₕ(LSEₕ)， L<sub>head</sub> = KL(Uniform(Hᴵ) ∥ π)<br>L̄ = log[(1/Hᴵ) Σₕ exp(LSEₕ)]</div><p>逐头 KL 对每个头的加性 logit 偏置不敏感：给一个头整体加常数，其 softmax 分布不变，却会使它支配 raw-logit Max-Max。L<sub>head</sub> 惩罚这种跨头漂移；实现时可合并到共享 LSE 的单个 KL 形式。</p><h3>压缩后改为窗口级监督</h3><p>Teacher 先计算 token 级 softmax 概率，再对四 token 窗口求和；Student 先池化 key，再计算窗口 logits。这两种运算顺序不等价，窗口级 KL 让学生学习逼近 teacher。训练时剔除当前 query 所在的 local block，防止一个池化窗口混入未来 token；主注意力仍保留因果掩码下的本地信息。</p><div class="note">本文所说的“训练索引器”是可学习的检索评分与压缩表示，不意味着 Top-k 的离散索引操作本身可微。论文还报告：省略跨头 LSE 约束时，大规模长训中会发生尺度漂移与检索崩溃（原图 3）。</div><p class="small">来源：§3.2.2、图 2–3、公式 (9)–(13)（pp.10–14）；§3.4.2、图 8（pp.19–20）。</p>''')
section('lookahead','06 / HIDE THE WAIT','两层 lookahead：提前算索引，提前搬 KV',timing+'''<p>第 n 层的 Indexer 使用第 n−2 层<strong>注意力残差之后、MoE 之前</strong>的隐藏状态，但保留第 n 层自己的归一化和索引器参数。主注意力仍使用第 n 层当前隐藏状态；前两层使用各自输入。</p><div class="formula">xᴵₙ = RMSNormₙ(stopgrad(x′<sub>n−2</sub>))<br>索引参数：来自目标层 n；主分支输入：仍为 xₙ</div><p>这和直接复用前一层选中的块不同。论文附录 D 指出，直接复用其他层或其他 query 的 Top-k 可能丢掉目标层所需证据；lookahead 复用的是较早的表示，再由目标层自己的索引器重新判断。</p><h3>缓存卸载的准确含义</h3><p>完整主分支 KV 可放在 Host 内存或分层存储中，每层只将选中的块预取到 GPU；索引器仍要扫描历史，压缩后的索引 key 缓存承担全库寻址。不要把“full KV-cache offloading”理解成所有索引状态也无需 HBM。</p>'''+lookfig+'''<p>直接切换而不训练时，选定的 m=2 pre-MoE 使 RULER-32K MK 从 81.80% 降为 70.20%，减少 11.60 个百分点。正式模型在训练中途切换并继续训练：论文报告 32K MK 在首次切换后评测恢复，128K MK 在 17.5K iterations 达到 99.8%。这不是“免费、完全无质量损失”的推理补丁。</p><p class="small">来源：§3.3、表 5、图 4–6（pp.14–18）。图 6 的继续训练实验与表 5 的 training-free 快照不是同一条对照曲线，不能拼接虚构恢复过程。</p>''')
section('systems','07 / KERNELS &amp; MAGISPARSE','算法之外：内核与上下文并行系统','''<h3>细粒度选块，不要求使用小计算块</h3><p>MSA2 用 16-token 逻辑块精细选择，但内核可将多个选中块 gather 到较大的连续片上计算 tile。选择粒度与矩阵运算粒度分离，使稀疏性和 Tensor Core 利用率不必互相牺牲。</p><div class="cards"><div class="card"><strong>前向：流水重叠 softmax</strong><p>把某一 tile 的指数计算与其他 tile 的 QKᵀ 或 PV 计算重叠，单独调度输出重缩放；分数和权重留在片上。</p></div><div class="card"><strong>反向：合并共享 KV 梯度</strong><p>Q-outer 遍历中，dQ 在片上累加；dK 与 dV 先在片上合并，再更新同一 FP32 KV 梯度累加器。</p></div><div class="card"><strong>Top-k：精确选择更省流量</strong><p>将 16-bit 分数编码与 16-bit block ID 打包成 32-bit key。先采样估阈值，再全候选验证和细化，保留对输入分数的精确 Top-k。</p></div><div class="card"><strong>KL：融合重算与归约</strong><p>一个融合内核重建 teacher/student 权重、按组平均、按窗口求和并计算梯度，减少中间张量写回。</p></div></div><p>论文以 1M=1,048,576 tokens 为例，16-token 块产生 65,536 个候选，ID 恰好可用 16 bit。候选数、精度和上下文边界与紧凑表示有关，不能视为无限长度的固定编码方案。</p><h3>MagiSparse 的三个系统步骤</h3><ol><li><strong>按因果工作量调度 chunks：</strong>采用最小堆或拓扑感知分配，平衡 token 数和可见注意力区域；同文档 chunks 共用 KV 前缀，避免大量 padding。</li><li><strong>计算通信重叠：</strong>Index key 交换与主分支投影重叠；主分支 KV 交换与索引评分、Top-k 重叠。反向同样按双分支依赖安排通信。</li><li><strong>只交换必要的因果可见数据：</strong>按 varlen causal mask 裁剪后，再进行节点级请求合并和发送负载均衡。</li></ol><div class="formula">因果掩码裁剪 → 节点内合并请求 → 跨节点传输 → 目标节点内分发<br>三阶段方案再增加：发送前通过节点内互联均衡各 NIC 负载</div>'''+commfig+'''<p>在 1,000 个 512K packing microbatches、CP=64 上，掩码裁剪使全量 KV 通信减少 <strong>68.7%</strong>；节点级合并进一步使剩余跨节点通信减少 <strong>77.2%</strong>。三阶段均衡主要降低最忙 rank 的发送量，并不进一步减少总跨节点通信：两阶段与三阶段的每 rank 平均量均为 31.0K，直接交换为 135.8K。</p><div class="caution">68.7% 与 77.2% 对应不同阶段、不同分母，不能直接相加成“节省 145.9%”。同样，图 10 是通信量，不是通信耗时或整模型吞吐。</div><p>论文并未采用“只交换各 query Top-k 并集”的最细过滤作为默认路径：短上下文下该并集已覆盖超过 95% 的可见 KV，额外收益较小，却引入更复杂的动态同步。MagiSparse 选择可在取 batch 时预计算、跨层复用的 mask 元数据。</p><p class="small">来源：§4.1–4.3、图 11–18（pp.21–30）。1M 候选计算是对原文 65,536 候选的算术解释。</p>''')
section('results','08 / EVIDENCE','实验数据：效率收益与质量代价','''<h3>A. 稀疏注意力内核有效吞吐</h3>'''+perffig+'''<p>相对 MSA，MSA2 在 BF16 forward/backward 达到 3.98× / 1.54×，在 FP8 prefill/decode 达到 4.48× / 8.00×。不同方法使用各自 head 配置；不能据此宣称相同参数配置下算法本身快 8 倍，也不能宣称 M4 整体解码 tokens/s 快 8 倍。</p><p class="small">原图给出相对 TFLOP/s，没有在该比较图表中列出绝对 TFLOP/s 与完整运行配置；本报告不补造硬件型号、batch size 或端到端延迟。</p><h3>B. 为什么还需要压缩索引器？</h3>'''+indexfig+table(['历史长度','Indexer / ms','总 prefill / ms','Indexer 占比'],[[h,a,b,f'{c}%'] for h,a,b,c in zip(hist,index,total,shares)])+'''<p>从 64K 到 1008K 历史，索引器占比由 16.6% 升至 66.0%；即使主分支只看固定 token 预算，全历史索引扫描仍会成为瓶颈。Softmax Pool 就是在减轻这一项，而非再次压缩主分支 value。</p><h3>C. 4× Softmax Pool 的 training-free 质量</h3>'''+compression+'''<p class="small">原表 7（p.20）；RULER-24K，每任务 500 条样本，表内为论文报告的 exact-match 百分数。Softmax Pool 由校准 query 均值初始化，未进行压缩训练；差值为本报告计算。</p><p>这组结果显示非均匀池化的初始化能接近未压缩基线，但不同任务有升有降。大模型切换后的原图 9–10 还报告：梯度范数约在 160B 训练 tokens 内回到切换前水平；部分 256K/512K 长上下文能力约在 420B tokens 内恢复。相对于大规模训练可能是较短阶段，绝不是零训练成本。</p><h3>D. 必须保留的反例：单 token key 检索</h3>'''+limitfig+'''<p>附录 F 另用 1,000 个基础提示 × 8 个相位，构造 <strong>8,000 条、128K 上下文</strong>的单 token key 测试。所有层压缩后平均准确率为 <strong>68.2%</strong>，未压缩为 <strong>97.2%</strong>；随 key 在四 token 窗口中的位置移动，还出现周期为 4 的波动。</p><p>图 9 则是<strong>另一组 800 条提示</strong>上的分层消融，不能与 8,000 条相位诊断的平均数直接混用。它说明少数检索关键层的压缩可能主导失败；论文默认仍选择全层 4× 压缩。</p><div class="note">图 27 的相位曲线没有逐点列出 MSA2 精确数值，因此本报告引用正文提供的均值与表 11 明确列出的消融数据，不从图像臆测逐点准确率。</div><p class="small">来源：§3.4.3（pp.20–21）、附录 F、图 26–28 与表 11（pp.47–50）。</p>''')
section('limits','09 / COMPLEXITY &amp; LIMITS','复杂度和结论应如何理解',table(['组件','单步 decode / 一个 query','完整序列 prefill（忽略常数）'],[['主稀疏注意力','固定 kB 预算，注意力读取不随 N 线性扩大','O(N·kB)，k、B 固定时对 N 线性'],['压缩后索引点积','O(N/C)，C=4','仍为 O(N²/C)'],['Top-k 候选','约 N/B 个块','每个 query 都需要选择'],['持久缓存','主 KV 为 O(N)；索引 key 为 O(N/C)','存储仍随长度增长']])+'''<p class="small">复杂度为根据 §2.2、§3.4、§4.1 的机制整理，省略 heads、维度等常数与 Top-k 算法细节；并非论文实测耗时拟合。并行化和 lookahead 改善调度，不改变扫描的渐进复杂度。</p><ul><li><strong>稀疏不等于整个模型线性。</strong>主注意力固定预算，但索引器仍扫描历史，全序列 prefill 的索引部分仍保留二次项。</li><li><strong>更少的缓存元素不等于同倍数整机省内存。</strong>模型参数、激活、索引缓存、量化元数据、暂存区和主机存储仍需预算。</li><li><strong>lookahead 的效果依赖执行重叠。</strong>索引计算、主机到 GPU 带宽、EP 通信与可用窗口都影响是否能隐藏等待，图示不能替代部署测量。</li><li><strong>压缩会丢失精细位置信息。</strong>对单 token 证据和固定窗口边界尤其敏感，附录中的退化不应被正文总体收益掩盖。</li><li><strong>质量数据来自不同规模和训练阶段。</strong>小模型 head 消融、training-free 大模型切换、继续训练恢复和内核比较回答不同问题，不能合成一条“全方位无损”的结论。</li></ul><div class="note"><strong>核心结论：</strong>MSA2 的价值是把表示设计、索引训练、GPU 内核与分布式调度一起优化。共享 KV 提升复用，Max-Max 降低索引运算成本，Softmax Pool 减少扫描量，lookahead 将等待移出关键路径；收益成立于这些机制协同及相应训练适配之下。</div>''')
section('sources','SOURCE MAP','论文来源与阅读索引','''<p><strong>Xunhao Lai, Vito Zhang, Yufeng Yang, et al. / MiniMax</strong><br><em>MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale</em></p><p>本报告依据用户提供的 52 页 PDF 制作，未使用其他论文替换或补齐实验数据。本文“p.”与“pp.”均指 PDF 内印刷页码。重绘图、派生计算和原文数据已分别标注。</p>'''+table(['主题','论文位置'],[['总体架构 / 部署配置','图 1；§1–2；pp.1、3–5'],['共享 KV / rotary-free value','§3.1；表 1–2；pp.6–9；附录 B'],['Max-Max / LSE 约束','§3.2；图 2–3；表 3–4；pp.9–14'],['lookahead / 训练恢复','§3.3；图 4–6；表 5；pp.14–18'],['Softmax Pool / 窗口 KL','§3.4；图 7–10；表 6–7；pp.18–21'],['硬件原理 / 内核性能','§4.1–4.2；图 11–13；pp.21–26'],['MagiSparse / 通信','§4.3；图 14–18；pp.26–30'],['压缩的单 token 局限','附录 F；图 26–28；表 11；pp.47–50'],['其他压缩方案','附录 G；表 12–13；pp.50–52']])+'''<details><summary>源文件位置</summary><p class="small" style="overflow-wrap:anywhere">/home/hello/Documents/papers/MiniMax_Sparse_Attention_v2.pdf</p></details><div class="tools"><button type="button" onclick="window.print()">打印 / 保存为 PDF</button><button type="button" onclick="window.scrollTo({top:0,behavior:'smooth'})">返回顶部</button></div>''')
nav=[('overview','01 · 核心思想'),('architecture','02 · 架构与配置'),('main','03 · 共享 KV 主分支'),('index','04 · 索引与压缩'),('training','05 · 索引器训练'),('lookahead','06 · 两层 lookahead'),('systems','07 · 内核与系统'),('results','08 · 数据与实验'),('limits','09 · 复杂度与边界'),('sources','来源索引')]
hero='''<header class="hero"><div class="eyebrow">MINIMAX · SPARSE ATTENTION · PAPER EXPLAINED</div><h1>MSA2</h1><h2>从稀疏计算，到真正高效的长上下文</h2><p>MiniMax Sparse Attention 2:<br>Hardware-Efficient Long-Context Modeling at Frontier Scale</p><div class="tags"><span>Shared-KV MQA</span><span>Max-Max Indexer</span><span>Softmax Pool</span><span>2-layer Lookahead</span><span>MagiSparse</span></div><div class="metrics"><div class="metric"><strong>2048 tokens</strong><span>每 query 的主注意力选择预算</span></div><div class="metric"><strong>¼ KV</strong><span>主分支缓存元素量，相对 MSA</span></div><div class="metric"><strong>8.00×</strong><span>FP8 decode 内核 TFLOP/s，相对 MSA</span></div></div></header>'''
html='<!DOCTYPE html><html lang="zh-CN"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="description" content="MiniMax Sparse Attention 2 中文论文解读：共享KV、多头索引、Softmax Pool、两层lookahead、MagiSparse及实验数据。"><title>MiniMax Sparse Attention 2（MSA2）· 中文论文介绍</title><style>'+css+'</style></head><body><div class="layout"><aside aria-label="目录"><strong>MiniMax / MSA2</strong>'+''.join(f'<a href="#{i}">{t}</a>' for i,t in nav)+'</aside><main>'+hero+''.join(parts)+'<footer>MSA2 · 中文论文解读 · 2026-12-12 · 单文件离线 HTML · 内嵌 SVG，无外部脚本、图片或字体依赖</footer></main></div></body></html>'
p=root/'MiniMax_Sparse_Attention_v2_Summary.html';p.write_text(html,encoding='utf-8');print(p, p.stat().st_size,'bytes;',seq,'SVG figures')
