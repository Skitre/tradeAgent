import { useTranslation } from 'react-i18next';
import type { CSSProperties } from 'react';
import { cn, fmtSignedUsd } from '../lib/utils';
import type { CategoryAverages } from '../types';

interface Props {
  userData: CategoryAverages;
}

const AXES: { labelKey: string; key: keyof CategoryAverages }[] = [
  { labelKey: 'radar.crypto', key: 'cryptoProfit' },
  { labelKey: 'radar.commodity', key: 'commodityProfit' },
  { labelKey: 'radar.bstock', key: 'bstockProfit' },
  { labelKey: 'radar.prediction', key: 'predictionProfit' },
];

/**
 * 持仓页「品类」面板：个人四品类（加密 / 大宗 / bStock / 预测）累计盈亏拆解。
 */
export function RadarChart({ userData }: Props) {
  const { t } = useTranslation('strategy');
  const rows = AXES.map(a => ({ ...a, val: Number(userData[a.key] || 0) }));
  const total = rows.reduce((s, r) => s + r.val, 0);
  const maxAbs = Math.max(...rows.map(r => Math.abs(r.val)), 0);
  const allZero = maxAbs === 0;

  return (
    <div className="rad">
      <div className="rad-sum">
        <span>{t('radar.subtitle')}</span>
        <b className={cn('nf', total === 0 ? 'mute' : total > 0 ? 'up' : 'dn')}>
          {total === 0 ? '₮0.00' : fmtSignedUsd(total)}
        </b>
      </div>
      <div className="rad-bars">
        {rows.map(r => {
          const pct = maxAbs > 0 ? (Math.abs(r.val) / maxAbs) * 50 : 0;
          const pos = r.val > 0;
          const neg = r.val < 0;
          return (
            <div key={r.key} className="rad-row">
              <span className="rad-lbl">{t(r.labelKey)}</span>
              <span className="rad-trk" aria-hidden="true">
                <i
                  className={cn(pos && 'p', neg && 'n')}
                  style={{ '--w': `${pct}%` } as CSSProperties}
                />
              </span>
              <b className={cn('nf', r.val === 0 ? 'mute' : pos ? 'up' : 'dn')}>
                {r.val === 0 ? '₮0.00' : fmtSignedUsd(r.val)}
              </b>
            </div>
          );
        })}
      </div>
      {allZero && <p className="rad-empty">{t('radar.empty')}</p>}
    </div>
  );
}
