# Miai J とのベンチマーク（it_01000.pt）: 本番の牌山の数を変えた記録

12/24 09:35 JST（本番の結果を見る前）: 本番の牌山を 100 から 161 に変更（種 20000〜20099 に 20100〜20160 を足す。判定は Δ=3、Δ'=3.80 は使わない）。理由: 試しの分散の上限 1107.0 では、100牌山で見分けられる差は 3.80 で、Δ=3 の差を合格と出せる確率が約6割にとどまるため。手順書 4.2 の4 の上限と 4.3 の『足さない』から外れる。決める材料は試しの分散と時間だけで、本番の結果は誰も見ていない（main.*・logs_main は合わせるまで開かない）。足す分が打ち切れなければ同じ条件で打ち直し、100牌山だけの判定には戻らない。Shijun さんの了承 12/24 09:35 JST。GitHub に push した時刻: このファイルを足したコミットを push した時刻（GitHub のブランチ bench1000-record の記録）。

## 控え

- モデル: runs\hj-sp-R1-s0\checkpoints\it_01000.pt（SHA256 4f1da85ca69fa746dc0839a62c01330062c8221f8f8412ca2790363080aa9b44）
- コード: 6281345（PR #25 のマージ）
- Miai: 重み riichi-4p-2612.safetensors（SHA256 00c647edef44bccef45b5df36ee5f2181fc6070bd26253968461dcb3892bae04）、mikiri b3dc2eabefb5a7c5019a4b25927678225ac45b89、mikiri.json（J = [1,1,1,5]）SHA256 fed04bf336e561adb7f3adac91d908ac0a600e62a5e151dc211131953ab7020c、mikiri_c.dll（native-avx2、/arch:AVX2 /D__FMA__）SHA256 8de6e181e5bcc594d0aaa36579f8cc10184ee7d416376d7388b195ba565913a2
- 卓: --mode 2v2 --ruleset holojan --require-kiriage --device cpu --jobs 10 --keep-games --quiet
- 入れ替えの試験（種 50000〜50009）: OK（12/23）
- 試し（種 30000〜30039、240半荘）: var_upper80 1107.0、seeds_needed 161
- 本番（種 20000〜20099）: 12/24 08:59:27 JST に開始
