import lab6 as l
import matplotlib.pyplot as plt
import nbformat as nb
from pathlib import Path
from matplotlib.patches import Rectangle

def diagram(c,labels,name):
 fig,ax=plt.subplots(figsize=(max(8,len(c.ops)*.36),max(2.6,c.n*.48)))
 for y,label in enumerate(labels):ax.hlines(y,0,len(c.ops)+1,color='#8b949e',lw=.8);ax.text(-.2,y,label,ha='right',va='center',fontsize=10)
 for x,(g,qs) in enumerate(c.ops,1):
  if g in ('cx','ccx'):
   ax.vlines(x,min(qs),max(qs),color='#173d68',lw=1.2)
   for q in qs[:-1]:ax.plot(x,q,'o',color='#173d68',ms=4)
   ax.plot(x,qs[-1],'o',mfc='white',mec='#173d68',ms=9);ax.plot(x,qs[-1],'+',color='#173d68',ms=8)
  else:
   ax.add_patch(Rectangle((x-.22,qs[-1]-.23),.44,.46,fc='#e7edf5',ec='#173d68'));ax.text(x,qs[-1],g.upper(),ha='center',va='center',fontsize=8)
 ax.set_xlim(-1,len(c.ops)+1.2);ax.set_ylim(c.n-.4,-.6);ax.axis('off');fig.tight_layout();fig.savefig(l.FIG/name,dpi=180,bbox_inches='tight');plt.close(fig)
diagram(l.direct(),['A','B','X','S','C'],'00_full_adder.png')
diagram(l.f_circuit(True),['A','B','C','D','E','F','aux'],'00_function.png')
# Notebook is an executable entry point, with existing results shown separately.
n=nb.v4.new_notebook();n.metadata.kernelspec={'display_name':'Python 3','language':'python','name':'python3'}
n.cells=[nb.v4.new_markdown_cell('# Лабораторная работа №6. Квантовые сумматоры. Алгоритм Гровера\nСтудент №26, вариант №12.\n\nУстановите зависимости `pip install -r requirements.txt`. NumPy-режим проверен; Qiskit/Aer не был доступен в среде подготовки.'),nb.v4.new_code_cell("from pathlib import Path\nimport lab6\n# Выберите 'qiskit' после установки Qiskit/Aer; 'numpy' для независимой проверки.\nbackend = 'qiskit'\nsummary = lab6.run(backend, shots=512)\nsummary"),nb.v4.new_markdown_cell('## Просмотр таблиц, результатов и схем\nCSV-файлы содержат полные проверки; графики строятся при запуске.')] 
for k,title,files,imgs in [(1,'Сумматоры',['task1_full.csv','task1_ripple.csv'],['00_full_adder.png','01_depth.png']),(2,'Функция варианта',['task2_truth.csv'],['00_function.png']),(3,'Шум',['task3_noise.csv'],['02_noise.png']),(4,'Оракул и диффузор',[],[]),(5,'Один ответ',['task5_curve.csv','task5_repeats.csv'],['03_grover.png','04_repeats.png']),(6,'Несколько решений',['task6_summary.csv'],['05_multiple.png','06_many.png']),(7,'Сравнение вариантов',['task7_variants.csv','task7_noise.csv'],['07_group_5.png','07_group_6.png','07_group_7.png','08_grover_noise.png'])]:
 n.cells.append(nb.v4.new_markdown_cell(f'## Задание {k}. {title}'))
 src='from IPython.display import display, Image\nimport csv\n'
 for f in files:src+=f"with open('results/{f}',encoding='utf-8-sig') as f:\n    rows=list(csv.reader(f))\n    print(*rows[:17],sep='\\n')\n"
 for f in imgs:src+=f"display(Image(filename='figures/{f}'))\n"
 if k==4:src+="print(summary['oracle_checks'], summary['grover_n3'])\n"
 n.cells.append(nb.v4.new_code_cell(src))
nb.write(n,'SMZKS_Lab6_Variant12.ipynb')
