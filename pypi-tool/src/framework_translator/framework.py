from abc import ABC, abstractmethod
from typing import List, Dict, Type, Optional


class Framework(ABC):
    """Base framework class"""
    
    @property
    @abstractmethod
    def name(self) -> str:
        pass
    
    @property
    @abstractmethod
    def language(self) -> str:
        pass
    
    @property
    @abstractmethod
    def group(self) -> str:
        pass


class PythonFramework(Framework):
    """Base class for Python frameworks"""
    
    @property
    def language(self) -> str:
        return "python"


class MachineLearningFramework(PythonFramework):
    """Base class for Python machine learning frameworks"""
    
    @property
    def group(self) -> str:
        return "ml"


class JAXFramework(MachineLearningFramework):
    @property
    def name(self) -> str:
        return "jax"


class TensorFlowFramework(MachineLearningFramework):
    @property
    def name(self) -> str:
        return "tensorflow"


class PyTorchFramework(MachineLearningFramework):
    @property
    def name(self) -> str:
        return "pytorch"


class ScikitLearnFramework(MachineLearningFramework):
    @property
    def name(self) -> str:
        return "scikit-learn"


class FrameworkRegistry:
    """Registry to manage framework instances and queries"""
    
    def __init__(self):
        self._frameworks = [
            JAXFramework(),
            TensorFlowFramework(),
            PyTorchFramework(),
            ScikitLearnFramework(),
        ]
    
    def get_supported_languages(self) -> List[str]:
        """Get list of supported languages"""
        languages = set()
        for framework in self._frameworks:
            languages.add(framework.language)
        return sorted(list(languages))
    
    def get_supported_groups(self, language: str) -> List[str]:
        """Get list of supported groups for a language"""
        groups = set()
        for framework in self._frameworks:
            if framework.language.lower() == language.lower():
                groups.add(framework.group)
        return sorted(list(groups))
    
    def get_supported_frameworks(self, group: str) -> List[str]:
        """Get list of supported frameworks for a group"""
        frameworks = []
        for framework in self._frameworks:
            if framework.group.lower() == group.lower():
                frameworks.append(framework.name)
        return sorted(frameworks)
    
    def get_framework_by_name(self, name: str) -> Optional[Framework]:
        """Get framework instance by name"""
        for framework in self._frameworks:
            if framework.name.lower() == name.lower():
                return framework
        return None
    
    def get_frameworks_by_language(self, language: str) -> List[Framework]:
        """Get all frameworks for a language"""
        return [f for f in self._frameworks if f.language.lower() == language.lower()]
    
    def get_frameworks_by_group(self, group: str) -> List[Framework]:
        """Get all frameworks for a group"""
        return [f for f in self._frameworks if f.group.lower() == group.lower()]


# Global registry instance
registry = FrameworkRegistry()
