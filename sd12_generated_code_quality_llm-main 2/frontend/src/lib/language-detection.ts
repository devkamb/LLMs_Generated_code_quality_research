// Detects the framework and returns the framework identifier (e.g., "pytorch", "java8", "dotnet4")
export const detectLanguage = (code: string): string => {
  // Python frameworks
  if (/import torch|nn\.Module|torch\.|from torch/.test(code)) {
    return "pytorch";
  }
  if (/import jax|from flax import linen as nn|@nn\.compact/.test(code)) {
    return "jax";
  }
  
  // Python 2 vs 3 detection
  // Python 2 indicators: print statements, raw_input, xrange, unicode literals
  if (/\bprint\s+[^(]|\braw_input\(|\bxrange\(|u'|u"/.test(code)) {
    return "python2";
  }
  
  // Python 3 indicators (if has python-like syntax but not Python 2)
  if (/(def\s+\w+\(|import\s+\w+|from\s+\w+\s+import|class\s+\w+)/.test(code) && !/\bprint\s+[^(]/.test(code)) {
    return "python3";
  }
  
  // .NET detection
  // .NET 4 indicators: older namespace patterns, async void patterns
  if (/(namespace\s+\w+|using\s+System;|public\s+class\s+\w+)/.test(code) && /\.NET\s*Framework|async\s+void|ConfigureAwait/.test(code)) {
    return "dotnet4";
  }
  
  // General C# (assume .NET 4 if we detect C# syntax)
  if (/(namespace\s+\w+|using\s+System;|public\s+class\s+\w+|Console\.WriteLine)/.test(code)) {
    return "dotnet4";
  }
  
  // Java detection
  // Java 8 indicators: lambda expressions, Optional, Stream API, but no newer features
  if (/(public\s+class|public\s+static\s+void\s+main|import\s+java\.)/.test(code)) {
    // Check for Java 8 patterns
    if (/->|Stream\.|Optional\.|@FunctionalInterface/.test(code)) {
      return "java8";
    }
    // Default to Java 8 if we see Java syntax
    return "java8";
  }
  
  // JavaScript/TypeScript
  if (/\bvar\s+\w+|function\s+\w+\(/.test(code) && !/\bconst\s|\blet\s/.test(code)) {
    return "javascript";
  }
  
  if (/\bconst\s+\w+|\blet\s+\w+|=>|import .* from/.test(code)) {
    return "typescript";
  }
  
  // AngularJS detection
  if (/angular\.module|\$scope|\$http|ng-/.test(code)) {
    return "angularjs";
  }
  
  return "—";
};
