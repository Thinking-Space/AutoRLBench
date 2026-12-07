/* People shown on the Team page, in display order.
   name:        display name
   handle:      GitHub username, used only for the avatar (github.com/<handle>.png);
                leave empty to show initials instead
   affiliation: one line, e.g. "University · Lab" */
const TEAM = [
    { name: 'Joy Lim*', handle: 'JoylimJY', affiliation: 'Tsinghua University' },
    { name: 'Yinghao Chen*', handle: 'yhyayi', affiliation: 'Tsinghua University' },
    { name: 'Bingxiang He*', handle: 'HBX-hbx', affiliation: 'Tsinghua University' },
    { name: 'Yuxin Zuo*', handle: 'yuxinzuo', affiliation: 'Tsinghua University' },
    { name: 'Lifan Yuan', handle: 'lifan-yuan', affiliation: 'University of Illinois Urbana-Champaign' },
    { name: 'Cheng Qian', handle: 'qiancheng-apodex', affiliation: 'University of Illinois Urbana-Champaign' },
    { name: 'Hao Peng', handle: 'h-peng17', affiliation: 'Tsinghua University' },
    { name: 'Yaohui Li', handle: 'lif1014', affiliation: 'Tsinghua University' },
    { name: 'Jiarui Yuan', handle: '1rubbishyuan', affiliation: 'Tsinghua University' },
    { name: 'Yuan Gao', handle: 'Zaogezi', affiliation: 'Tsinghua University' },
    { name: 'Yicheng He', handle: 'hyc6666hyc', affiliation: 'Tsinghua University' },
    { name: 'Zixuan Fu', handle: 'Zixuan-Fu', affiliation: 'Tsinghua University' },
    { name: 'Yaxuan Li', handle: 'YaxuanLi-cn', affiliation: 'Tsinghua University' },
    { name: 'Zixi Chen', handle: 'Jccc1025', affiliation: 'Tsinghua University' },
    { name: 'Shouzheng Huang', handle: 'Huangsz2021', affiliation: 'Harbin Institute of Technology (Shenzhen)' },
    { name: 'Jinyang Wu', handle: 'jinyangwu', affiliation: 'Tsinghua University' },
    { name: 'Junlin Yang', handle: 'YangJL2003', affiliation: 'Tsinghua University' },
    { name: 'Xin Huang', handle: 'NaCresp', affiliation: 'Tsinghua University' },
    { name: 'Yong Yan', handle: 'RADLEWIS', affiliation: 'Tsinghua University' },
    { name: 'Pengyi Li', handle: 'lipengyi0829', affiliation: 'FusionBrain Lab' },
    { name: 'Shulin Tian', handle: 'shulin16', affiliation: 'Nanyang Technological University' },
    { name: 'Lingfeng Jin', handle: 'LingFengJ', affiliation: 'ETH Zurich' },
    { name: 'Kaixiang Zhao', handle: 'kzhao5', affiliation: 'Brigham Young University' },
    { name: 'Sikuan Yan', handle: 'yansikuan', affiliation: 'LMU Munich' },
    { name: 'Haoyang Su', handle: 'Hoyant-Su', affiliation: 'Fudan University, Shanghai Innovation Institute' },
    { name: 'Dengzhe Hou', handle: 'dengzhe-hou', affiliation: 'Tohoku University' },
    { name: 'Zhizhou Wang', handle: 'Jeffjeno', affiliation: 'Southwest Jiaotong University' },
    { name: 'Bo Chen', handle: 'bochencs', affiliation: 'University of Hong Kong' },
    { name: 'pkulium', handle: 'pkulium', affiliation: 'Iowa State University' },
    { name: 'Tommaso Cerruti', handle: 'tommasocerruti', affiliation: 'Stanford University, ETH Zurich' },
    { name: 'YuHao Wu', handle: 'Wchanging', affiliation: 'Beijing University of Posts and Telecommunications' },
    { name: 'Mingzhe Li', handle: 'Mubuky', affiliation: 'Fudan University, Shanghai Innovation Institute' },
    { name: 'Jialin Ren', handle: 'BugSmith', affiliation: 'Tsinghua University' },
    { name: 'Bingxu An', handle: 'Alstratic', affiliation: 'University of Chinese Academy of Sciences' },
    { name: 'Xuyang Yuan', handle: 'yuan-xuyang', affiliation: 'Shanghai Jiao Tong University' },
    { name: 'Ruijia Zhang', handle: 'Richard-ZZZ', affiliation: 'Johns Hopkins University' },
    { name: 'Ziqi Zhou', handle: 'ziqi-zhou02', affiliation: 'Duke University' },
    { name: 'Jiankai Sun', handle: 'Jiankai-Sun', affiliation: 'Independent Researcher' },
    { name: 'Junwei He', handle: 'jweihe', affiliation: 'University of Chinese Academy of Sciences' },
    { name: 'Jiaye Lin', handle: 'ljy2222', affiliation: 'Tsinghua University' },
    { name: 'Maoqi Liu', handle: 'Estrellajer', affiliation: 'Beijing University of Posts and Telecommunications' },
    { name: 'Qingle Liu', handle: 'Aoraku', affiliation: 'Tsinghua University' },
    { name: 'Yanzhou Wang', handle: 'enjoythelogic-cloud', affiliation: 'Tsinghua University' },
    { name: 'Shuhan Wang', handle: 'Susan0711', affiliation: 'Tsinghua University' },
    { name: 'Jianing Yin', handle: 'CatherineYin1213', affiliation: 'University of Pennsylvania' },
    { name: 'Purva Chiniya', handle: 'PurvaChiniya', affiliation: 'Independent Researcher' },
    { name: 'Haoxuan Pan', handle: 'merak0514', affiliation: 'Tsinghua University' },
    { name: 'Qingfeng He', handle: 'heqf21', affiliation: 'Tsinghua University' },
    { name: 'Yaolun Zhang', handle: 'Mercury7353', affiliation: 'Oregon State University' },
    { name: 'Pengcheng Huang', handle: 'passionate11', affiliation: 'Northeastern University' },
];

/* The institution wall below the team grid, in display order:
   Tsinghua first, then Stanford and Cornell, the remaining
   universities by QS / public standing; ModelBest and Shanghai
   Innovation Institute sit directly after Shanghai Jiao Tong
   University, FusionBrain Lab at the end. */
const INSTITUTIONS = [
    'Tsinghua University',
    'Stanford University',
    'Cornell University',
    'University of Illinois Urbana-Champaign',
    'University of Cambridge',
    'ETH Zurich',
    'University of Pennsylvania',
    'Duke University',
    'Johns Hopkins University',
    'University of Washington',
    'Georgia Institute of Technology',
    'Nanyang Technological University',
    'University of Hong Kong',
    'Chinese University of Hong Kong',
    'University of Chinese Academy of Sciences',
    'Fudan University',
    'Shanghai Jiao Tong University',
    'Shanghai Innovation Institute',
    'LMU Munich',
    'Tohoku University',
    'Harbin Institute of Technology (Shenzhen)',
    'Northeastern University',
    'Iowa State University',
    'Oregon State University',
    'Brigham Young University',
    'Beijing University of Posts and Telecommunications',
    'Southwest Jiaotong University',
    'FusionBrain Lab'
];

/* The logos on the Team page all live in one image, images/institutions.png:
   a single row of 29 cells (120x60 each, rendered at 2x -> 6960x120).
   INSTITUTION_LOGOS maps each institution to its cell. To add an
   institution, drop its logo file into page/scripts/institutions/
   (untracked), extend compose-strip.html there, and re-render it headless
   at window-size 6960x120. */
const INSTITUTION_LOGOS = {
    'Tsinghua University': 0,
    'Harbin Institute of Technology (Shenzhen)': 1,
    'University of Pennsylvania': 2,
    'Johns Hopkins University': 3,
    'Fudan University': 4,
    'FusionBrain Lab': 5,
    'Tohoku University': 6,
    'Duke University': 7,
    'Brigham Young University': 8,
    'Nanyang Technological University': 9,
    'Southwest Jiaotong University': 10,
    'Shanghai Jiao Tong University': 11,
    'Shanghai Innovation Institute': 12,
    'University of Illinois Urbana-Champaign': 13,
    'University of Hong Kong': 14,
    'Oregon State University': 15,
    'Northeastern University': 16,
    'University of Chinese Academy of Sciences': 17,
    'LMU Munich': 18,
    'Iowa State University': 19,
    'University of Cambridge': 21,
    'Stanford University': 22,
    'ETH Zurich': 23,
    'Chinese University of Hong Kong': 24,
    'University of Washington': 25,
    'Georgia Institute of Technology': 26,
    'Cornell University': 27,
    'Beijing University of Posts and Telecommunications': 28
};
