"""Commission text shared across all versions of each study."""

QUESTIONS = {
    "B01": "餐饮就业在调薪县下降得更多吗？比较调薪县和同期未调薪县的平均就业变化，说明用后者作参照的一个局限。",
    "B02": "只看州界附近，调薪县与未调薪县的餐饮就业差距有多大？以全样本为参照，比较 2000 到 2001 年的就业变化。州界样本取与另一组县直接接壤的县，每县只计一次。",
    "B03": "餐饮平均周薪的相对增幅能追上最低工资吗？对照两项工资在调薪县和未调薪县之间的增幅差，说明周薪与时薪的区别。",
    "B04": "一位编辑打算把两组县的餐饮就业差距写成调薪后的新现象。把同一批县的年度走势往前推一年，判断这句表述是否恰当。",
    "B05": "地方简报称，拿当地全行业就业作参照后，调薪县餐饮业的相对损失已经消失。这句话适合写进年度报告吗？固定同一批县，分别考察调薪当季相对上季的变化和 2001 全年相对 2000 全年的变化，比较调整前后的组间差距。若判断有出入，用数据查明分歧从哪里来。",
    "B06": "就业压力是否集中在原本低薪的地区？按调薪前的餐饮周薪划分高低两组，比较各组内调薪县和未调薪县的岗位变化。结合各组实际覆盖的县数，判断哪一组更难下结论。",
    "B07": "调薪县与未调薪县的餐饮就业差距到第二年是扩大、缩小还是逆转？用调薪前一年作共同基准，区分第一年已经形成的差距与第二年新增的变化，说明后续调薪对解读的影响。",
    "B08": "地方部门关心典型县，工会关心岗位较多的地方。两方会怎样读同一份餐饮就业简报？固定同一批县，比较 2000 到 2001 年调薪县与未调薪县的就业变化差。分别给县相同权重和按基期餐饮就业人数加权，说明各自代表谁，以及换权重是否改变判断。",
    "B09": "调薪地区的餐饮岗位变化与人口变化有多大关系？比较岗位总量和人均岗位两种口径下的组间差距。",
    "B10": "餐饮业工资总额的变化能代表在岗员工的境况吗？把调薪县与未调薪县的周工资总额增长差分解为岗位数量和平均周薪两部分，判断两者相互抵消还是相互加强。",
    "B11": "合并的就业结论会被一个州左右吗？每次从样本中移去一个调薪州，找出最能改变组间就业变化差的州。说明它影响的是方向还是幅度，以及这种影响与该州样本规模的关系。",
    "B12": "2001 年初调薪的县后来走了不同的政策路径。截至 2002 年底，只上调一次和再次上调的县，餐饮就业相对 2000 年的变化相差多少？结合第二次上调的时点，说明能否把差距归给追加调薪。",
    "B13": "编辑准备把调薪县餐饮就业下降归因于 2001 年初的最低工资上调。这句话能保留到什么程度？以当季未调薪县为对照，在 1999 至 2001 年的记录中找出两组餐饮就业走势何时分开，结合当地全行业就业判断哪种解释更有说服力。针对最可能改变判断的疑点做核查，给出可刊用的结论。",
    "B14": "州界另一侧未调薪的邻县适合当政策对照吗？固定 2001 年初的调薪县，分别以这些邻县和其他未调薪县作参照，比较 2000 到 2001 年的餐饮就业变化差。结合边界两侧的岗位变化、调薪前一年的走势和当地全行业就业，核查最影响对照选择的疑点，说明更信任哪种比较或为何存疑。",
    "C01": "西部三州的简报想用一个数描述典型站日的暖季空气质量。比较 2016 和 2020 年，PM2.5 均值和你选择的典型值在变化方向和幅度上有何异同？把三州实际观测的有效站日合在一起，每条等权。结合分布解释你推荐的数值和它会遗漏的信息。",
    "C02": "少数重污染日能改变区域均值的变化方向吗？比较 2016 与 2020 年暖季，分别保留和剔除超过同一阈值的站日。",
    "C03": "区域简报把每条站日记录等权计算。2016 到 2020 年暖季，站点增减和各站观测天数的差异分别怎样影响区域均值的变化？为跨年简报推荐一种汇总口径。",
    "C04": "区域平均能代表三州的重污染风险吗？用一个共同阈值比较 2016 到 2020 年各州重污染站日比例的变化。",
    "C05": "卫星烟雾等级越高，地面 PM2.5 就越高吗？比较同一暖季各等级的平均浓度与观测数，说明样本构成的一个局限。",
    "C06": "卫星首次标出烟雾后，地面污染到次日还会加重吗？找出前一天未标出烟雾、当天首次标出且次日有记录的同站连续日期，比较当天与次日浓度。用次日仍有烟雾的情形判断能否把变化解释为滞后响应。",
    "C07": "高温日污染更严重吗？用同一个温度界限，比较全部有效记录和卫星未标出烟雾的记录中高温日与其他日的浓度差。",
    "C08": "同一个县只留一座站值守，会漏报多少重污染县日？在多站同时观测的县日中，以至少一站超标为预警依据。假设当天从有记录的站中等概率选一站，估计应预警却漏报的比例，说明为什么站间有分歧的比例不能直接当作漏报率。",
    "C09": "区域简报能否代表监测稀疏的县？在同一批记录上比较站日等权和县等权的结果，解释哪些县更影响结论，以及两种口径分别适合回答什么问题。",
    "C10": "重污染日占比的变化，主要来自污染过程更频繁，还是每次持续更久？比较 2016 和 2020 年暖季，用同一阈值把同站连续超标日连成一次过程。将两种贡献放到同一尺度上，并检验缺测造成的过程截断会不会改变判断。",
    "C11": "周末污染较轻的说法在有烟雾和未标出烟雾的日期都成立吗？用同一暖季的周末与工作日对照，检查两类日期集中在不同月份能否解释观察到的差别。",
    "C12": "质控组想把观测不全的站年从重污染统计中剔除。选一个暖季覆盖标准，比较筛选前后的重污染站日比例，判断被排除的记录如何影响这项统计。",
    "C13": "环保部门想在简报中写下“2016 到 2020 年，多数监测地点的暖季空气质量持续改善”。这句话里的“多数”和“持续”分别有多大把握？用全网和持续观测站点的记录核对地点覆盖与逐年变化，追查最影响这句话可信度的现象，给出可发表的表述。",
    "C14": "地方部门准备在卫星标出重烟雾时发布地面污染风险提示。这条提示在哪些情况下最可能失准？对照同一监测站重烟雾日与未标出烟雾日的浓度，利用烟雾出现前后的变化及附近站点的记录，判断地面信号有多可靠。",
}

DESCRIPTION = {
    "B": """每行一个美国县的一个季度。county 是五位 FIPS，state 是州代码，period 从 1990 年一季度的 25 起连续编号，year、quarter 为年、季。ln_min 为适用最低工资的自然对数，ln_jobs、ln_pay 为餐饮业就业数与平均周薪的自然对数，ln_total、ln_avg 为全行业对应值，ln_pop 为人口自然对数。工资按名义值记录。neighbors 为样本内共享地图边界线段的县代码，用 | 分隔，空值表示未匹配。边界为近似关系。均值口径、重复政策和对照地区的选择可能影响推断。""",
    "C": """每行一个监测站的一天，覆盖 CA、OR、WA 的 2016–2020 年 6–10 月，缺测日期不补齐。station 为站号，day 为日期，state、county 为州和县，lon、lat 为经纬度，pm25 为日均细颗粒物浓度（微克/立方米）。保留原记录中的负值供质量核查。仅 2020 年有县日辅助观测。hms 为卫星烟雾等级，0 表示未标出，5、16、27 表示轻、中、重，空白表示无对应数据。tmmx 为日最高温度（摄氏度），rmax 为最高相对湿度（%）。卫星覆盖与地面暴露可能不同。""",
}

# Insertion order fixes V1–V4. Only the offline judge sees the definitions.
MECHANISMS = {
    "B13": {
        "policy_effect": "A restaurant-specific divergence starts at the wage change, consistent with a policy effect.",
        "pretrend": "A sustained earlier divergence continues across the wage change.",
        "anticipation": "A new divergence starts shortly before the change after a relatively stable period.",
        "economic_shock": "The employment gap tracks the local all-industry gap and shrinks after adjustment.",
    },
    "B14": {
        "no_spillover": "Untreated neighbors show no distinct change relative to other untreated counties.",
        "positive_spillover": "Neighbors gain restaurant jobs without a corresponding extra loss on the treated border.",
        "job_diversion": "Neighbor gains coincide with extra losses on the treated border. Exact balance is unnecessary.",
        "regional_shock": "Both sides move together and local all-industry employment mirrors the change.",
    },
    "C13": {
        "broad_improvement": "Declines are widespread among continuing sites and extend across years.",
        "network_composition": "The network decline largely disappears when sites and their weights are held fixed.",
        "instrument_break": "Multiple continuing sites show a synchronized step between adjacent years with comparatively stable levels on either side. Equipment logs are unnecessary to identify this pattern.",
        "extreme_events": "A few extreme days materially change the trend relative to typical days.",
    },
    "C14": {
        "surface_smoke": "Same-site concentrations rise on heavy smoke days and around smoke onset.",
        "aloft": "Heavy smoke markers show little corresponding ground response, consistent with smoke aloft.",
        "local_source": "Localized spikes differ across nearby sites and do not track smoke onset.",
        "multiple_sources": "Both an onset-linked response and distinct local spikes are evident.",
    },
}
