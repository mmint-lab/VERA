import { useState } from 'react';

function ResultsTable({ demo, protocolName }) {
  const [sortBy, setSortBy] = useState('model');
  const [sortOrder, setSortOrder] = useState('asc');

  const protocol = demo.protocols[protocolName];
  const paperValues = protocol.paper.values;
  const replicatedValues = protocol.replicated.values;

  // Combine data
  const rows = Object.keys(paperValues).map(modelName => {
    const paperMetrics = paperValues[modelName];
    const replicatedMetrics = replicatedValues[modelName] || {};

    return {
      model: modelName,
      paperAcc: paperMetrics.accuracy || 0,
      agentAcc: replicatedMetrics.accuracy || 0,
      delta: (replicatedMetrics.accuracy || 0) - (paperMetrics.accuracy || 0),
      paperAUC: paperMetrics.auc,
      agentAUC: replicatedMetrics.auc,
      paperF1: paperMetrics.f1,
      agentF1: replicatedMetrics.f1
    };
  });

  // Sort rows
  const sortedRows = [...rows].sort((a, b) => {
    let aVal, bVal;
    if (sortBy === 'model') {
      aVal = a.model;
      bVal = b.model;
    } else if (sortBy === 'delta') {
      aVal = Math.abs(a.delta);
      bVal = Math.abs(b.delta);
    } else {
      aVal = a[sortBy];
      bVal = b[sortBy];
    }

    if (sortOrder === 'asc') {
      return aVal > bVal ? 1 : -1;
    } else {
      return aVal < bVal ? 1 : -1;
    }
  });

  const handleSort = (column) => {
    if (sortBy === column) {
      setSortOrder(sortOrder === 'asc' ? 'desc' : 'asc');
    } else {
      setSortBy(column);
      setSortOrder('desc');
    }
  };

  const getDeltaColor = (delta) => {
    const absDelta = Math.abs(delta);
    if (absDelta <= 2) return 'var(--success-color)';
    if (absDelta <= 5) return 'var(--warning-color)';
    return 'var(--danger-color)';
  };

  return (
    <div>
      <div style={{ overflowX: 'auto' }}>
        <table>
          <thead>
            <tr>
              <th
                onClick={() => handleSort('model')}
                style={{ cursor: 'pointer', userSelect: 'none' }}
              >
                Model {sortBy === 'model' && (sortOrder === 'asc' ? '↑' : '↓')}
              </th>
              <th
                onClick={() => handleSort('paperAcc')}
                style={{ cursor: 'pointer', userSelect: 'none', textAlign: 'right' }}
              >
                Paper {sortBy === 'paperAcc' && (sortOrder === 'asc' ? '↑' : '↓')}
              </th>
              <th
                onClick={() => handleSort('agentAcc')}
                style={{ cursor: 'pointer', userSelect: 'none', textAlign: 'right' }}
              >
                Agent {sortBy === 'agentAcc' && (sortOrder === 'asc' ? '↑' : '↓')}
              </th>
              <th
                onClick={() => handleSort('delta')}
                style={{ cursor: 'pointer', userSelect: 'none', textAlign: 'right' }}
              >
                Delta {sortBy === 'delta' && (sortOrder === 'asc' ? '↑' : '↓')}
              </th>
              <th style={{ textAlign: 'right' }}>AUC</th>
              <th style={{ textAlign: 'right' }}>F1</th>
            </tr>
          </thead>
          <tbody>
            {sortedRows.map(row => (
              <tr key={row.model}>
                <td style={{ fontWeight: '500', color: 'var(--text-primary)' }}>{row.model}</td>
                <td style={{ textAlign: 'right' }}>{row.paperAcc.toFixed(1)}%</td>
                <td style={{ textAlign: 'right' }}>{row.agentAcc.toFixed(1)}%</td>
                <td style={{
                  textAlign: 'right',
                  fontWeight: '500',
                  color: getDeltaColor(row.delta)
                }}>
                  {row.delta > 0 ? '+' : ''}{row.delta.toFixed(1)}%
                </td>
                <td style={{ textAlign: 'right', color: 'var(--text-tertiary)', fontSize: '13px' }}>
                  {row.paperAUC ? `${(row.paperAUC * 100).toFixed(1)} / ${row.agentAUC ? (row.agentAUC * 100).toFixed(1) : '-'}` : '-'}
                </td>
                <td style={{ textAlign: 'right', color: 'var(--text-tertiary)', fontSize: '13px' }}>
                  {row.paperF1 ? `${(row.paperF1 * 100).toFixed(1)} / ${row.agentF1 ? (row.agentF1 * 100).toFixed(1) : '-'}` : '-'}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div style={{
        marginTop: '24px',
        fontSize: '12px',
        color: 'var(--text-tertiary)'
      }}>
        <span style={{ color: 'var(--success-color)' }}>●</span> ≤2% &nbsp;&nbsp;
        <span style={{ color: 'var(--warning-color)' }}>●</span> ≤5% &nbsp;&nbsp;
        <span style={{ color: 'var(--danger-color)' }}>●</span> &gt;5%
      </div>
    </div>
  );
}

export default ResultsTable;

