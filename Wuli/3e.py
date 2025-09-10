import numpy as np
from netCDF4 import Dataset
import matplotlib.pyplot as plt
import matplotlib as mpl
from pylab import *

import numpy as np
# [ 0.02697947  0.08423391 -0.00265798  0.13271973] # 1900 2000
# [0.02211127 0.06689078 0.02073906 0.08699745] 百分之90置信域
# [0.02781001 0.08502494 0.03500362 0.12879583] 百分之95置信域
# [0.01734627,0.05871214, 0.07528881, 0.16844174]
# [0.02015863 0.07360851 0.01512714 0.09756563]
std_trend_up950_1 = np.array([0.02015863,0.02211127,0.01512714, 0.02073906]).reshape(1,4,1)
std_trend_up950_2 = np.array([0.02015863,0.02211127,0.01512714 ,0.02073906]).reshape(1,4,1)
# expansion [1,4,1] -> [2,4,2] -> [2,2,4]
std_trend_up950_1 = np.repeat(np.repeat(std_trend_up950_1, 2, axis=0), 2, axis=2).reshape(2,2,4)
std_trend_up950_2 = np.repeat(np.repeat(std_trend_up950_2, 2, axis=0), 2, axis=2).reshape(2,2,4)
std_trend_up950_1[1,:,:] = std_trend_up950_2[0,:,:]
# std_trend = np.array([
#     [-0.0016098698825578513 ,-0.001387520735637904, -0.0064119304033037955 ,-0.0015842581213357664],
#     [0.003370220643742732  ,-0.0009169501513754426, -0.002289642308758632, 0.0005879943496436526]
# ])

std_trend = np.array([
    [-0.003768701141902013 ,0.00047144741737468993, -0.00012774775418455953 ,-0.0033056867234814813],
    [0.002384962350145718  ,0.0028408972075651775, 0.00970496560773563, 0.001731491423850626]
])
# [0.04055404 0.02118104 0.01038673 0.03715859]
# [-0.00722256 -0.06611407  0.00243115 -0.05988509]
#
# [0.0493371  0.01723276 0.02982753 0.03326164]
# [ 0.02554119  0.11683715 -0.03337363 -0.0241573 ]
'''
Era5 tas, Merra2 tas,Era5 tsl,    
'''
'''

Northwest Russia
North-Central Russia
Northeast Russia and Northwestern North America
Northeastern North America

'''
# plt.subplot2grid((27,15),(0,0),rowspan=11,colspan=7)
plt.figure(figsize=(4, 6))
# mpl.rcParams['hatch.linewidth'] = 0.4
# plt.rcParams["pdf.fonttype"] = 42
# mpl.rcParams['hatch.color'] = 'gray'

color1 = ['blue','green','orange','red']
x = np.array([0, 0.5,1,1.5])
bar1 = plt.bar(x-0.1, std_trend[0,:], 0.17, error_kw=dict(lw=0.6, capsize=2, capthick=0.6),  color=color1[:], edgecolor='black', linewidth=0.0, zorder=6)
bar2 = plt.bar(x+0.07, std_trend[1,:], 0.17, error_kw=dict(lw=0.6, capsize=2, capthick=0.6), color=color1[:], edgecolor='black', linewidth=0.0, zorder=6,hatch='/////')
bar3 = plt.bar(x+11, std_trend[1,:], 0.1, error_kw=dict(lw=0.6, capsize=2, capthick=0.6), color='white', edgecolor='black', linewidth=1.0, zorder=6 )
bar4 = plt.bar(x+11, std_trend[1,:], 0.1,  error_kw=dict(lw=0.6, capsize=2, capthick=0.6), color='white', edgecolor='black', linewidth=1.0, zorder=6,hatch='/////' )

plt.xticks(x, ['NR', 'NCR','NRANNA','NNA'])
# Western and Central Africa region
# Northern Europe and Northern Russia region
# Central Asia to Western North America region
# Western North America and Western Canada region
plt.ylabel(r'Normalized NST s.d. trend',fontsize=12)

plt.xlim([-0.30,1.75])
plt.ylim([-0.004, 0.01])
plt.axhline(y=0, color='black', linestyle='--', linewidth=1)
leg_list1 = ['1982-2022', '2002-2022']
l1 = plt.legend([bar3[0], bar4[0]], leg_list1,
            loc=(0.1, 0.88), prop={'size':10}, ncol=1, frameon=False)



# plt.axhline(1.45, xmin=0.455, xmax=0.61, color='black', linestyle='solid', linewidth=0.3, zorder=12)
# plt.axhline(1.45, xmin=0.4, xmax=0.6, color='black', linestyle='solid', linewidth=0.3, zorder=12)
# plt.title('b', x=-0, y=0.96, ha='left', fontsize=0, weight='bold')
plt.savefig('/home/gis/lxh/结果图/Fig3c.png', dpi=300)
plt.show()
'''
相关性的离散程度的趋势
'''