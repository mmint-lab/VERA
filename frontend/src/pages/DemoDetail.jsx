import { useState, useEffect } from 'react';
import { useParams, Link } from 'react-router-dom';
import axios from 'axios';
import ResultsTable from '../components/ResultsTable';
import MetricsChart from '../components/MetricsChart';
import ThreeWayComparison from '../components/ThreeWayComparison';

function DemoDetail() {
  const { demoId } = useParams();
  const [demo, setDemo] = useState(null);
  const [threeWay, setThreeWay] = useState(null);
  const [blueprint, setBlueprint] = useState(null);
  const [code, setCode] = useState(null);
  const [activeTab, setActiveTab] = useState('overview');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    fetchDemoDetail();
  }, [demoId]);

  const fetchDemoDetail = async () => {
    try {
      const response = await axios.get(`http://localhost:8000/api/demos/${demoId}`);
      setDemo(response.data);

      // Check if it's a three-way demo
      if (demoId === 'article1_three_way') {
        const threeWayResponse = await axios.get(`http://localhost:8000/api/demos/${demoId}/three-way`);
        setThreeWay(threeWayResponse.data);
      }

      setLoading(false);
    } catch (err) {
      console.error('Error fetching demo:', err);
      setError(err.message);
      setLoading(false);
    }
  };

  const fetchBlueprint = async () => {
    if (blueprint) return; // Already loaded
    try {
      const response = await axios.get(`http://localhost:8000/api/demos/${demoId}/blueprint`);
      setBlueprint(response.data.content);
    } catch (err) {
      console.error('Error fetching blueprint:', err);
    }
  };

  const fetchCode = async () => {
    if (code) return; // Already loaded
    try {
      const response = await axios.get(`http://localhost:8000/api/demos/${demoId}/code`);
      setCode(response.data.content);
    } catch (err) {
      console.error('Error fetching code:', err);
    }
  };

  if (loading) {
    return (
      <div className="loading">
        <div className="spinner"></div>
        <p style={{ marginTop: '16px' }}>Loading demo...</p>
      </div>
    );
  }

  if (error || !demo) {
    return (
      <div className="container">
        <div className="card" style={{ textAlign: 'center', color: 'var(--danger-color)' }}>
          <h2>⚠️ Demo Not Found</h2>
          <p>{error}</p>
          <Link to="/" className="btn btn-primary" style={{ marginTop: '16px' }}>
            ← Back to Home
          </Link>
        </div>
      </div>
    );
  }

  const protocolName = Object.keys(demo.protocols)[0];
  const protocol = demo.protocols[protocolName];

  const tabs = [
    { id: 'overview', label: 'Overview' },
    { id: 'results', label: 'Results' },
    { id: 'visualizations', label: 'Visualizations' },
    ...(threeWay ? [{ id: 'three-way', label: '🏆 Three-Way' }] : []),
    { id: 'blueprint', label: 'Blueprint' },
    { id: 'code', label: 'Code' }
  ];

  return (
    <div className="container">
      {/* Header */}
      <div style={{ marginBottom: '48px' }}>
        <Link to="/" style={{ color: 'var(--text-secondary)', textDecoration: 'none', fontSize: '13px', display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
          ← Back
        </Link>
        <h1 style={{ fontSize: '32px', fontWeight: '600', marginTop: '16px', marginBottom: '8px', letterSpacing: '-0.02em' }}>
          {demo.paper_title}
        </h1>
        <p style={{ color: 'var(--text-secondary)', fontSize: '14px' }}>
          {demo.dataset_name} · {protocolName.replace('kfold', 'K-Fold ')}
        </p>
      </div>

      {/* Tabs */}
      <div style={{
        borderBottom: '1px solid rgba(255, 255, 255, 0.08)',
        marginBottom: '32px',
        display: 'flex',
        gap: '0'
      }}>
        {tabs.map(tab => (
          <button
            key={tab.id}
            onClick={() => {
              setActiveTab(tab.id);
              if (tab.id === 'blueprint') fetchBlueprint();
              if (tab.id === 'code') fetchCode();
            }}
            style={{
              padding: '12px 20px',
              border: 'none',
              background: 'transparent',
              color: activeTab === tab.id ? 'var(--text-primary)' : 'var(--text-tertiary)',
              borderBottom: activeTab === tab.id ? '2px solid var(--text-primary)' : '2px solid transparent',
              cursor: 'pointer',
              fontWeight: '500',
              fontSize: '14px',
              transition: 'all 0.15s ease',
              marginBottom: '-1px'
            }}
          >
            {tab.label}
          </button>
        ))}
      </div>

      {/* Tab Content */}
      {activeTab === 'overview' && (
        <div>
          <div style={{
            display: 'flex',
            gap: '48px',
            marginBottom: '48px',
            flexWrap: 'wrap'
          }}>
            <div>
              <div style={{ fontSize: '11px', color: 'var(--text-tertiary)', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: '4px' }}>
                EQ Score
              </div>
              <div style={{ fontSize: '28px', fontWeight: '600' }}>
                {(demo.scores.EQ * 100).toFixed(1)}%
              </div>
            </div>
            <div>
              <div style={{ fontSize: '11px', color: 'var(--text-tertiary)', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: '4px' }}>
                RM Score
              </div>
              <div style={{ fontSize: '28px', fontWeight: '600', color: 'var(--success-color)' }}>
                {(demo.scores.RM * 100).toFixed(1)}%
              </div>
            </div>
            <div>
              <div style={{ fontSize: '11px', color: 'var(--text-tertiary)', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: '4px' }}>
                E2E Score
              </div>
              <div style={{ fontSize: '28px', fontWeight: '600' }}>
                {(demo.scores.E2E * 100).toFixed(1)}%
              </div>
            </div>
            <div>
              <div style={{ fontSize: '11px', color: 'var(--text-tertiary)', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: '4px' }}>
                Models
              </div>
              <div style={{ fontSize: '28px', fontWeight: '600' }}>
                {Object.keys(protocol.paper.values).length}
              </div>
            </div>
          </div>

          <div className="card">
            <h3 style={{ marginBottom: '16px', fontSize: '15px', fontWeight: '600' }}>Metrics</h3>
            <div style={{ fontSize: '14px', color: 'var(--text-secondary)', lineHeight: '1.8' }}>
              <p style={{ marginBottom: '8px' }}><strong style={{ color: 'var(--text-primary)' }}>EQ</strong> — Experiment Quality: how well the setup was detected</p>
              <p style={{ marginBottom: '8px' }}><strong style={{ color: 'var(--text-primary)' }}>RM</strong> — Reproducibility Match: similarity to paper results</p>
              <p><strong style={{ color: 'var(--text-primary)' }}>E2E</strong> — End-to-End: full pipeline completion</p>
            </div>
          </div>
        </div>
      )}

      {activeTab === 'results' && (
        <ResultsTable demo={demo} protocolName={protocolName} />
      )}

      {activeTab === 'visualizations' && (
        <div>
          <MetricsChart demo={demo} protocolName={protocolName} />
          
          {demo.figures.length > 0 && (
            <div style={{ marginTop: '32px' }}>
              <h4 style={{ marginBottom: '16px', fontSize: '13px', fontWeight: '600', color: 'var(--text-secondary)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Figures</h4>
              <div style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(auto-fill, minmax(400px, 1fr))',
                gap: '16px'
              }}>
                {demo.figures.map((fig, idx) => (
                  <div key={idx} className="card" style={{ padding: '12px' }}>
                    <img
                      src={`http://localhost:8000${fig}`}
                      alt={`Figure ${idx + 1}`}
                      style={{ width: '100%', borderRadius: '6px' }}
                    />
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {activeTab === 'three-way' && threeWay && (
        <ThreeWayComparison data={threeWay} />
      )}

      {activeTab === 'blueprint' && (
        <div>
          <h3 style={{ marginBottom: '16px', fontSize: '15px', fontWeight: '600' }}>Extracted Blueprint</h3>
          {blueprint ? (
            <pre style={{
              background: 'var(--bg-secondary)',
              padding: '20px',
              borderRadius: '8px',
              overflow: 'auto',
              fontSize: '13px',
              lineHeight: '1.6',
              color: 'var(--text-secondary)'
            }}>
              {blueprint}
            </pre>
          ) : (
            <div className="loading">
              <div className="spinner"></div>
              <p>Loading...</p>
            </div>
          )}
        </div>
      )}

      {activeTab === 'code' && (
        <div>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '16px' }}>
            <h3 style={{ fontSize: '15px', fontWeight: '600' }}>Replication Script</h3>
            <button
              onClick={() => {
                const blob = new Blob([code], { type: 'text/plain' });
                const url = URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = url;
                a.download = 'replication_standalone.py';
                a.click();
              }}
              className="btn btn-secondary"
              style={{ fontSize: '13px', padding: '8px 14px' }}
            >
              Download
            </button>
          </div>
          {code ? (
            <pre style={{
              background: 'var(--bg-secondary)',
              color: 'var(--text-secondary)',
              padding: '20px',
              borderRadius: '8px',
              overflow: 'auto',
              fontSize: '13px',
              lineHeight: '1.6'
            }}>
              {code}
            </pre>
          ) : (
            <div className="loading">
              <div className="spinner"></div>
              <p>Loading...</p>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default DemoDetail;

