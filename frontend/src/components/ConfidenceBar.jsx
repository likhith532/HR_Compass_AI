import { motion } from 'framer-motion'
import './ConfidenceBar.css'

export default function ConfidenceBar({ value }) {
  const pct = Math.round(Math.max(0, Math.min(1, Number(value) || 0)) * 100)
  return (
    <div className="conf-wrap">
      <div className="conf-header">
        <span className="conf-label">Evidence relevance</span>
        <span className="conf-pct">{pct}% · retrieval score</span>
      </div>
      <div className="conf-track" role="meter" aria-label="Evidence relevance score" aria-valuemin="0" aria-valuemax="100" aria-valuenow={pct}>
        <motion.div className="conf-fill" initial={{ width: 0 }} animate={{ width: `${pct}%` }} transition={{ duration: 0.7, ease: 'easeOut', delay: 0.1 }} />
      </div>
      <span className="conf-label">Relevance score, not a probability of correctness.</span>
    </div>
  )
}
