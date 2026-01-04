import { Link } from 'react-router-dom';

function DemoCard({ demo }) {
  const getScoreColor = (score) => {
    if (score >= 0.8) return 'var(--success-color)';
    if (score >= 0.6) return 'var(--warning-color)';
    return 'var(--danger-color)';
  };

  return (
    <Link to={`/demo/${demo.id}`} style={{ textDecoration: 'none' }}>
      <div className="card" style={{ cursor: 'pointer' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: '12px' }}>
          <div style={{ flex: 1 }}>
            <h3 style={{ fontSize: '15px', fontWeight: '600', marginBottom: '4px', color: 'var(--text-primary)' }}>
              {demo.title}
            </h3>
            <p style={{ color: 'var(--text-tertiary)', fontSize: '13px', margin: 0 }}>
              {demo.dataset}
            </p>
          </div>
          {demo.demo_type === 'three_way' && (
            <span className="badge badge-info">
              3-Way
            </span>
          )}
        </div>

        <div style={{ display: 'flex', gap: '24px', alignItems: 'baseline' }}>
          <div>
            <span style={{ fontSize: '20px', fontWeight: '600', color: getScoreColor(demo.rm_score) }}>
              {(demo.rm_score * 100).toFixed(1)}%
            </span>
            <span style={{ fontSize: '12px', color: 'var(--text-tertiary)', marginLeft: '6px' }}>
              match
            </span>
          </div>
          <div style={{ fontSize: '13px', color: 'var(--text-secondary)' }}>
            {demo.models_count} model{demo.models_count !== 1 ? 's' : ''}
          </div>
        </div>
      </div>
    </Link>
  );
}

export default DemoCard;

