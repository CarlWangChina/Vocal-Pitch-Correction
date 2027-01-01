输入：用户演唱音频 + 参考旋律 → 输出：修音后的用户演唱。三子问题：对齐、门控、F0 写回+重合成。外加多说话人音色。

    2. 方法模块 + 关键路径
                                                                                                                                             
      环节: 可导对齐                                                                                                                   
      结构: NeuralKeypointAligner（零初始化残差头） + NeuralDTWAligner（恒等初始化 SoftDTW） → NeuralAlignmentPipeline                       
      关键路径: /data/code/PythonProjects/pitchfix/models/f0_align_e2e/final.pt（6.8MB）<br>/data/backup_mei4090/models/f0_align_e2e/final.  
      pt<br>/opt/data/backup_mei4090/models/f0_align_e2e/final.pt                                                                            
      ────────────────────────────────────────
      环节: 门控 v9                                                                                                                          
      结构: 25THz 帧级掩码链（gate_mid、pd 否决、ASR 否决、保护区、包络平滑）                                                                
      关键路径: /data/code/PythonProjects/pitchfix/weight_init/gate_model.py<br>/opt/data/backup_mei4090/weight_init/ 同理                   
      ────────────────────────────────────────                                                                                                
      环节: 可导门控                                                                                                                          
      结构: DifferentiableGate（阈值→sigmoid、滑窗 min→min 池化、短岛闭运算、持续开运算）                                                     
      关键路径: /data/code/PythonProjects/pitchfix/weight_init/svc_patch/diff_gate.py<br>/opt/data/backup_mei4090/weight_init/svc_patch/
      同理
      ────────────────────────────────────────
      环节: 多说话人                                                                                                                         
      结构: 动态分段音色向量 / 3 说话人聚类版
      关键路径: /data/code/PythonProjects/pitchfix/weight_init/multispk.py<br>/opt/data/backup_mei4090/weight_init/ 同理
      ────────────────────────────────────────
      环节: 重合成
      结构: SVC 重合成（samoye） → PC-NSF-HiFiGAN（OpenTune） → SiFi-GAN（MIT）                                                              
      关键路径: /data/code/PythonProjects/pitchfix/uvr_models/<br>/opt/data/opentune/models/pc_nsf_hifigan...<br>/opt/data/pfh/sif/ 同理

    3. 训练流程 + ckpt
                                                                                                                                             
      模型: f0_align_e2e                                                                                                               
      脚本: train_f0_align_e2e.py                                                                                                            
      数据: 时间偏移版参考音频                                                                                                         
      ckpt 位置: /data/code/PythonProjects/pitchfix/models/f0_align_e2e/final.pt<br>/opt/data/backup_mei4090/models/f0_align_e2e/final.pt    
      状态: ✅ 在用                                                                                                                  
      ────────────────────────────────────────                                                                                               
      模型: cost_gate2                                                                                                                       
      脚本: train_gate2.py                                                                                                                   
      数据: 11 首 + TTS 构造语音                                                                                                              
      ckpt 位置: /data/code/PythonProjects/pitchfix/models/cost_gate2/best.pt<br>/opt/data/backup_mei4090/models/cost_gate2/best.pt          
      状态: ✅ 在用                                                                                                                          
      ────────────────────────────────────────                                                                                               
      模型: DecisionNet (RF-APC)                                                                                                             
      脚本: train_rfapc.py
      数据: corpus_train.jsonl (10,062) + corpus_holdout.jsonl (536)
      ckpt 位置: /data/nfs/xiaoyu/audio_edit/rfapc_runs/v3_ft3/ckpt_latest.pt <br>（正在 60k 步训练）
      状态: ⬛ 进行
      ────────────────────────────────────────
      模型: PitchDiT (Turbo)
      脚本: engine/train.py                                                                                                                  
      数据: batch12 10,598 首 + VAE latent
      ckpt 位置: /data/nfs/xiaoyu/audio_edit/pitch_dit/engine/runs/pitchdit_b12/best.pt<br>/data/backup_mei4090/models/audio_align_ace_rvq/
      ckpts_phase3/latest.pt                                                                                                      
      状态: ✅ 在用
      ────────────────────────────────────────
      模型: ACE-Step VAE                                                                                                                     
      脚本:                                                                                                                                  
      数据:            
      ckpt 位置: /data/code/PythonProjects/pitchfix/models/ace-step/vae/<br>/opt/data/backup_mei4090/models/audio_align_ace_rvq/ 同理
      状态: ✅ 在用
      ────────────────────────────────────────
      模型: SiFi-GAN
      脚本:                                                                                                                                  
      数据:            
      ckpt 位置: /data/nfs/xiaoyu/pfh/sif/SiFiGAN-main/sifigan/<br>/data/nfs/xiaoyu/pfh/sif/sifigan_ck/model+stats/
      状态: ✅ 在用

    4. 已有结果（数值 + 口径）