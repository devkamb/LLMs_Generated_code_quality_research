/** @type {import('next').NextConfig} */
const nextConfig = {
  output: 'standalone',
  outputFileTracingRoot: '/Users/eitantuchin/sd12_generated_code_quality_llm/frontend',
  outputFileTracingIncludes: {
    '/**/*': ['./node_modules/**/*']
  }
}

module.exports = nextConfig
